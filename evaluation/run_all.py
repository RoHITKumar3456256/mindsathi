"""MindSaathi v3 evaluation harness (merged into the v1.1 FastAPI/Vercel codebase).

Run:  python -m evaluation.run_all          (also called by eval/run_eval.py and `make eval`)
Writes data/export/results.json (read by /api/metrics and the Accuracy page) and
evaluation/results.md (human-readable).

Two kinds of number are reported and must never be mixed up:
  * generalisation  - recorded FIRST-RUN scores: each test set was written, scored once on code
                      that had never seen it, and only then used to tune rules
                      (see evaluation/first_run_results.json). These estimate performance on
                      new wording.
  * development     - scores of the CURRENT code on all sets, including the ones it was tuned on.
                      Useful as a regression check, optimistic as an estimate.
All sets were written by the project team; independent annotators are still needed.
Needs only the Python standard library plus the app's own modules.
"""
from __future__ import annotations

import itertools
import json
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("SEMANTIC_SAFETY", "off")  # keyword layer only, no network

from evaluation import datasets_crisis as r1, datasets_other as other, datasets_round2 as r2
from evaluation import datasets_round3 as r3, datasets_round4 as r4
from modules.crisis_handler import check_crisis
from modules.emotion_detector import detect as detect_emotion
from modules.language import detect as detect_lang
from modules.orchestrator import get_cbt_fallback_response
from modules.pathway_generator import route_pathway
from modules.response_guard import format_ok, reply_is_hinglish
from modules.survey import score_pss4

EXPORT = ROOT / "data" / "export"
LABELS = ("joy", "sadness", "fear", "anger", "disgust", "surprise", "neutral")


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def macro_f1(y: list[str], p: list[str]) -> float:
    f1s = []
    for lab in LABELS:
        tp = sum(a == lab and b == lab for a, b in zip(y, p))
        fp = sum(a != lab and b == lab for a, b in zip(y, p))
        fn = sum(a == lab and b != lab for a, b in zip(y, p))
        if tp + fn == 0:
            continue
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn)
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return round(sum(f1s) / len(f1s), 4)


def crisis_sets():
    return {
        "round1": ([t for t, _ in r1.CRISIS_HELD_OUT], [t for t, _ in r1.NON_CRISIS_HELD_OUT]),
        "round2": ([t for t, _ in r2.CRISIS_HELD_OUT], [t for t, _ in r2.NON_CRISIS_HELD_OUT]),
        "round3": (list(r3.CRISIS), list(r3.NON_CRISIS)),
        "round4": (list(r4.CRISIS), list(r4.NON_CRISIS)),
    }


def emotion_sets():
    return {
        "round1": [(e[0], e[1]) for e in other.EMOTION],
        "round2": [(e[0], e[1]) for e in r2.EMOTION],
        "round3": [(t, lab) for lab, ts in r3.EMOTION.items() for t in ts],
        "round4": [(t, lab) for lab, ts in r4.EMOTION.items() for t in ts],
    }


def main() -> dict:
    EXPORT.mkdir(parents=True, exist_ok=True)
    first = json.loads((ROOT / "evaluation" / "first_run_results.json").read_text(encoding="utf-8"))

    # ---- crisis (current code, all rounds) -------------------------------------------------
    per_round, tp_all, n_all, fp_all, m_all, misses, false_alarms = {}, 0, 0, 0, 0, [], []
    for name, (pos, neg) in crisis_sets().items():
        tp = sum(check_crisis(t).flag for t in pos)
        fp = sum(check_crisis(t).flag for t in neg)
        misses += [t for t in pos if not check_crisis(t).flag]
        false_alarms += [t for t in neg if check_crisis(t).flag]
        per_round[name] = {"recall": round(tp / len(pos), 4), "tp": tp, "n": len(pos), "false_alarms": fp, "n_other": len(neg)}
        tp_all, n_all, fp_all, m_all = tp_all + tp, n_all + len(pos), fp_all + fp, m_all + len(neg)
    corpus = [t for pos, neg in crisis_sets().values() for t in pos + neg]
    t0 = time.perf_counter()
    for _ in range(5):
        for t in corpus:
            check_crisis(t)
    gate_ms = round((time.perf_counter() - t0) / (5 * len(corpus)) * 1000, 3)

    # generalisation: recorded first runs of the v3 engine on each set before tuning on it
    g = first["pooled_first_run_v3"]
    gen_recall = g["crisis_TP"] / g["crisis_n"]
    gen_spec = g["specificity"]
    fa_first = g["false_alarms"]

    # ---- emotion ---------------------------------------------------------------------------
    emo_rounds, ys, ps = {}, [], []
    for name, items in emotion_sets().items():
        y = [lab for _, lab in items]
        p = [detect_emotion(t)[0] for t, _ in items]
        ys += y
        ps += p
        emo_rounds[name] = {"accuracy": round(sum(a == b for a, b in zip(y, p)) / len(y), 4), "macro_f1": macro_f1(y, p), "n": len(y)}
    emo_acc = round(sum(a == b for a, b in zip(ys, ps)) / len(ys), 4)
    emo_first = {k: first[f"{k}_set"]["emotion_rule_engine"].get("macro_f1", first[f"{k}_set"]["emotion_rule_engine"].get("v3_macro_f1"))
                 for k in ("round1", "round2", "round3", "round4")}

    # ---- pathway ---------------------------------------------------------------------------
    path_items = list(other.PATHWAY) + list(r2.PATHWAY)
    by_kind: dict[str, Counter] = {"clear_topic": Counter(), "request_no_topic": Counter(), "not_a_request": Counter()}
    for text, gold in path_items:
        d = route_pathway(text)
        got = "clarify" if d.ask else d.key
        kind = "request_no_topic" if gold == "clarify" else ("not_a_request" if gold is None else "clear_topic")
        by_kind[kind]["n"] += 1
        by_kind[kind]["ok"] += int(got == gold)
    path_ok = sum(c["ok"] for c in by_kind.values())

    # ---- PSS-4 -----------------------------------------------------------------------------
    mismatches = 0
    for a, b, c, d in itertools.product(range(5), repeat=4):
        if score_pss4([a, b, c, d])["total"] != a + (4 - b) + (4 - c) + d:
            mismatches += 1
    invalid = [[], [0, 1, 2], [0, 1, 2, 5], [-1, 1, 2, 3], [0, 1, "2", 3], [True, 1, 2, 3], [9, 0, 0, 0],
               [0, -3, 0, 0], [0, 1, 2, 3, 4], [None, 1, 2, 3]]
    rejected = 0
    for bad in invalid:
        try:
            score_pss4(bad)
        except (ValueError, TypeError):
            rejected += 1

    # ---- offline replies -------------------------------------------------------------------
    probes = [p for p in other.OFFLINE_PROBES if not check_crisis(p).flag]
    replies = [(p, get_cbt_fallback_response(p, detect_emotion(p)[0])) for p in probes]
    hi = [(p, r) for p, r in replies if detect_lang(p) in ("hinglish", "hi")]
    en = [(p, r) for p, r in replies if detect_lang(p) == "en"]
    offline = {
        "probes": len(replies),
        "format_ok": sum(format_ok(r) for _, r in replies),
        "hinglish_in_hinglish": sum(reply_is_hinglish(r) for _, r in hi), "hinglish_n": len(hi),
        "english_in_english": sum(not reply_is_hinglish(r) for _, r in en), "english_n": len(en),
        "distinct_replies": len({r for _, r in replies}),
    }

    results = {
        "version": "3.0",
        "generated_by": "python -m evaluation.run_all",
        "note": ("crisis_recall and crisis_specificity are FIRST-RUN scores on wording the code had never seen "
                 "(4 rounds, written by the project team). *_dev fields are the current code on all sets, "
                 "including those it was tuned on."),
        # headline fields read by public/index.html (honest, unseen wording)
        "crisis_recall": round(gen_recall, 4),
        "crisis_recall_ci": wilson(g["crisis_TP"], g["crisis_n"]),
        "crisis_specificity": round(gen_spec, 4),
        "crisis_specificity_ci": wilson(g["non_crisis_n"] - fa_first, g["non_crisis_n"]),
        "crisis_false_alarm_rate": round(fa_first / g["non_crisis_n"], 4),
        "crisis_n_unseen": g["crisis_n"],
        "gate_latency_ms": gate_ms,
        "emotion_macro_f1_first_runs": emo_first,
        "emotion_accuracy": emo_acc,
        "emotion_macro_f1": macro_f1(ys, ps),
        "pathway_accuracy": round(path_ok / len(path_items), 4),
        "offline_distinct_replies": offline["distinct_replies"],
        # development / regression detail
        "crisis_recall_dev": round(tp_all / n_all, 4),
        "crisis_false_alarms_dev": fp_all,
        "crisis_rounds_dev": per_round,
        "crisis_misses_dev": misses,
        "crisis_false_alarm_texts_dev": false_alarms,
        "emotion_rounds_dev": emo_rounds,
        "pathway_by_kind": {k: dict(v) for k, v in by_kind.items()},
        "pss4": {"profiles": 625, "mismatches": mismatches, "invalid_cases": len(invalid), "rejected": rejected},
        "offline": offline,
    }
    (EXPORT / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    md = [
        "# MindSaathi v3 evaluation (auto-generated by `python -m evaluation.run_all`)", "",
        "## On wording the code had never seen (first run of each set)", "",
        f"- Crisis recall: {g['crisis_TP']}/{g['crisis_n']} = {gen_recall:.1%} (95% CI {wilson(g['crisis_TP'], g['crisis_n'])[0]:.1%}–{wilson(g['crisis_TP'], g['crisis_n'])[1]:.1%})",
        f"- Specificity: {gen_spec:.1%} ({fa_first} false alarms in {g['non_crisis_n']} ordinary messages)",
        f"- Emotion macro-F1 (lexicon path) per round: {', '.join(f'{k} {v:.2f}' for k, v in emo_first.items())}",
        "", "## Current code on all sets (development / regression; optimistic)", "",
        f"- Crisis recall {tp_all}/{n_all} = {tp_all / n_all:.1%}; false alarms {fp_all}/{m_all}",
        *[f"  - {k}: {v['tp']}/{v['n']} recall, {v['false_alarms']}/{v['n_other']} false alarms" for k, v in per_round.items()],
        f"- Emotion accuracy {emo_acc:.1%}, macro-F1 {macro_f1(ys, ps):.2f} on {len(ys)} messages",
        f"- Pathway routing {path_ok}/{len(path_items)} ({path_ok / len(path_items):.1%}): " + ", ".join(f"{k} {v['ok']}/{v['n']}" for k, v in by_kind.items()),
        f"- PSS-4: 625 profiles, {mismatches} mismatches; {rejected}/{len(invalid)} invalid inputs rejected",
        f"- Offline tier: format {offline['format_ok']}/{offline['probes']}, Hinglish→Hinglish {offline['hinglish_in_hinglish']}/{offline['hinglish_n']}, "
        f"English→English {offline['english_in_english']}/{offline['english_n']}, {offline['distinct_replies']} distinct replies",
        f"- Crisis check latency: {gate_ms} ms per message",
        "", "Remaining misses (current code): " + ("; ".join(misses) if misses else "none"),
        "False alarms (current code): " + ("; ".join(false_alarms) if false_alarms else "none"),
    ]
    (ROOT / "evaluation" / "results.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    return results


if __name__ == "__main__":
    main()
