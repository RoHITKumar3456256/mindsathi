"""Modern dark-orb UI components, TAM survey, and live accuracy panel for MindSaathi."""
from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
RESULTS_PATH = ROOT / "data" / "export" / "results.json"
TAM_CSV_PATH = ROOT / "data" / "export" / "tam_responses.csv"


def render_orb_hero(greeting: str = "Good Evening", subtitle: str = "Can I help you with anything?") -> None:
    """Render the glowing iridescent orb hero header matching the dark assistant aesthetic."""
    st.markdown(
        f"""
        <div style="text-align:center; padding: 2.2rem 1rem 1.2rem 1rem;">
            <div style="
                width: 84px; height: 84px; margin: 0 auto 1.2rem auto; border-radius: 50%;
                background: radial-gradient(circle at 30% 30%, #a5f3fc, #818cf8 45%, #f472b6 75%, #0f172a 100%);
                box-shadow: 0 0 36px rgba(129, 140, 248, 0.45), 0 0 72px rgba(244, 114, 182, 0.22);
            "></div>
            <h1 style="font-size: 2rem; font-weight: 600; color: #F8FAFC; margin: 0; letter-spacing: -0.02em;">
                {greeting}, MindSaathi.
            </h1>
            <p style="font-size: 1.25rem; color: #CBD5E1; margin: 0.35rem 0 0.75rem 0; font-weight: 400;">
                {subtitle}
            </p>
            <span style="
                display: inline-block; font-size: 0.75rem; color: #94A3B8;
                background: rgba(255,255,255,0.05); border: 1px solid rgba(255,255,255,0.12);
                padding: 4px 12px; border-radius: 999px;
            ">Wellbeing screening, not a diagnosis</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_feature_cards() -> None:
    """Render 3 clean dark glassmorphic feature cards below the chat input."""
    c1, c2, c3 = st.columns(3)
    cards = [
        (c1, "Exam & Academic Stress", "Hinglish-ready CBT pathways for exam nerves, backlogs, and deadlines."),
        (c2, "PSS-4 Stress Check", "Validated 4-item Perceived Stress Scale with state & monthly modes."),
        (c3, "Live Accuracy & Survey", "Real crisis-gate, emotion, and TAM usability metrics—zero fake data."),
    ]
    for col, title, desc in cards:
        with col:
            st.markdown(
                f"""
                <div style="
                    background: rgba(255,255,255,0.03); border: 1px solid rgba(255,255,255,0.09);
                    border-radius: 14px; padding: 1.1rem; min-height: 112px;
                ">
                    <div style="font-size: 0.95rem; font-weight: 600; color: #F1F5F9; margin-bottom: 0.35rem;">{title}</div>
                    <div style="font-size: 0.82rem; color: #94A3B8; line-height: 1.45;">{desc}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_how_it_works_and_accuracy() -> None:
    """Display the MindSaathi v1.1 pipeline and live metrics from data/export/results.json."""
    st.subheader("How MindSaathi Works")
    st.markdown(
        """
        Every message (typed, voice transcript, or intake text) passes through **one unified pipeline**:
        1. **Text Normalisation (`modules/text_norm.py`)**: NFKC, Devanagari-to-Latin transliteration (`मरना` → `marna`), repeated-letter collapsing (`dieeee` → `die`), and Hinglish spelling map (`nhi` → `nahi`, `sucide` → `suicide`).
        2. **Bilingual Safety Gate (`modules/safety.py`)**: Runs **before** any AI model. Detects explicit, indirect, self-harm, and Hinglish/Devanagari distress with exam-hyperbole and negation guards, logging only `time, route, rule_id` (never message text).
        3. **Language & Emotion Detection (`modules/language.py`, `modules/emotion_detector.py`)**: Word-boundary Hinglish/English lexicons, 3-token negation window, disgust list, and event cues (`exam failed`, `deadline`).
        4. **Pathway & Offline Orchestrator (`modules/pathway_generator.py`, `modules/orchestrator.py`)**: Routes CBT visual pathways and selects Hinglish/English offline templates when APIs are unavailable.
        """
    )

    st.subheader("Live Evaluation Metrics (`data/export/results.json`)")
    if RESULTS_PATH.exists():
        data = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Crisis Recall", f"{data.get('crisis_recall', 0) * 100:.1f}%")
        m2.metric("Crisis Specificity", f"{data.get('crisis_specificity', 0) * 100:.1f}%")
        m3.metric("Emotion Accuracy", f"{data.get('emotion_accuracy', 0) * 100:.1f}%")
        m4.metric("Pathway Accuracy", f"{data.get('pathway_accuracy', 0) * 100:.1f}%")
        st.caption(f"Safety Gate Latency: {data.get('gate_latency_ms', '—')} ms | Source: `data/export/results.json`")
    else:
        st.info("Not enough data yet. Run `python eval/run_eval.py` to generate live evaluation metrics.")


def render_tam_survey(participant_id: str) -> None:
    """Render the Technology Acceptance Model (TAM) 1-7 usability survey."""
    st.subheader("TAM Usability Survey (1 = Strongly Disagree, 7 = Strongly Agree)")
    st.caption("Your responses are stored anonymised in `data/export/tam_responses.csv` for Cronbach's alpha reliability analysis.")

    items = [
        ("PU1", "Using MindSaathi helps me manage academic stress more effectively."),
        ("PU2", "MindSaathi understands my Hinglish/English expressions well."),
        ("PEU1", "MindSaathi is easy to use without instructions."),
        ("PEU2", "Navigating between chat, PSS-4, and pathways is clear."),
    ]
    with st.form("tam_survey_form"):
        scores = {}
        for item_id, label in items:
            scores[item_id] = st.slider(label, min_value=1, max_value=7, value=5, key=f"tam_{item_id}")
        submitted = st.form_submit_button("Submit TAM Survey")
        if submitted:
            TAM_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
            exists = TAM_CSV_PATH.exists()
            with TAM_CSV_PATH.open("a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                if not exists:
                    writer.writerow(["time", "participant_id", "item_id", "value"])
                now = datetime.now(timezone.utc).isoformat()
                for item_id, val in scores.items():
                    writer.writerow([now, participant_id, item_id, val])
            st.success("Thank you! Your TAM survey responses have been saved.")
