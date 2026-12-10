# MindSaathi v3 evaluation

`python -m evaluation.run_all` scores the current code and writes `data/export/results.json`
(served by `/api/metrics`, shown on the Accuracy page) and `results.md`. Standard library only.

| File | Contents |
|---|---|
| `datasets_crisis.py` | Round 1: 110 crisis, 72 ordinary, 6 negated phrases |
| `datasets_round2.py` | Round 2: 60 crisis, 45 ordinary; 70 emotion; 30 pathway |
| `datasets_round3.py` | Round 3: 40 crisis, 30 ordinary; 70 emotion |
| `datasets_round4.py` | Round 4: 40 crisis, 30 ordinary; 42 emotion. Written before the v1.1 + v3 merge |
| `datasets_other.py` | Round-1 emotion (120), pathway (58) and offline probes (30) |
| `first_run_results.json` | The score of each set the first time it was run, before any rule was tuned on it |

**Read before quoting a number.** Each set was scored once, then its errors were used to add
general rules, so the current code scores 97–100% on them. Only the first-run numbers estimate
how the system handles new wording: pooled crisis recall 183/250 = 73.2% (95% CI 67–78%) with
2 false alarms in 177 ordinary messages. On round 4, unseen by both, v3 caught 27/40 and v1.1 6/40.
All sets were written by the project team. The next set should be written by a Hindi speaker and
a counsellor and scored once before any change. The DistilRoBERTa model and the LLM safety
check need network access and are not part of these numbers.
