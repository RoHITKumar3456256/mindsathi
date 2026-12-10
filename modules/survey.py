# PSS-4 Instrument Questions and Scoring Logic

PSS_QUESTIONS = [
    {
        "id": "pss1",
        "text": "In the last few minutes, how often have you felt that you were unable to control the important things in your life?",
        "reversed": False
    },
    {
        "id": "pss2",
        "text": "In the last few minutes, how often have you felt confident about your ability to handle your problems?",
        "reversed": True
    },
    {
        "id": "pss3",
        "text": "In the last few minutes, how often have you felt that things were going your way?",
        "reversed": True
    },
    {
        "id": "pss4",
        "text": "In the last few minutes, how often have you felt difficulties were piling up so high that you could not overcome them?",
        "reversed": False
    }
]

LIKERT_OPTIONS = {
    "Never": 0,
    "Almost Never": 1,
    "Sometimes": 2,
    "Fairly Often": 3,
    "Very Often": 4
}


PSS_MODES = {
    "state": "in the last few minutes",
    "validated": "in the last month",
}


def get_pss_questions(mode: str = "state") -> list[dict]:
    """Return PSS-4 questions with wording for 'state' or 'validated' mode."""
    if mode not in PSS_MODES:
        raise ValueError(f"Invalid PSS-4 mode: {mode!r}. Expected 'state' or 'validated'.")
    phrase = PSS_MODES[mode]
    return [
        {"id": "pss1", "text": f"In the {phrase[7:]}, how often have you felt that you were unable to control the important things in your life?", "reversed": False},
        {"id": "pss2", "text": f"In the {phrase[7:]}, how often have you felt confident about your ability to handle your problems?", "reversed": True},
        {"id": "pss3", "text": f"In the {phrase[7:]}, how often have you felt that things were going your way?", "reversed": True},
        {"id": "pss4", "text": f"In the {phrase[7:]}, how often have you felt difficulties were piling up so high that you could not overcome them?", "reversed": False},
    ]


def score_pss4(items: dict | list | tuple, mode: str = "state") -> dict:
    """Strictly validate 4 integer items (0-4) and mode ('state' or 'validated')."""
    if mode not in PSS_MODES:
        raise ValueError(f"Invalid PSS-4 mode: {mode!r}. Expected 'state' or 'validated'.")

    if isinstance(items, dict):
        keys = ("pss1", "pss2", "pss3", "pss4")
        if any(k not in items for k in keys):
            raise ValueError("PSS-4 requires all four items: pss1, pss2, pss3, pss4.")
        vals = [items[k] for k in keys]
    elif isinstance(items, (list, tuple)):
        if len(items) != 4:
            raise ValueError(f"PSS-4 requires exactly 4 items, got {len(items)}.")
        vals = list(items)
    else:
        raise ValueError("PSS-4 items must be a dict or 4-element sequence.")

    for idx, v in enumerate(vals, start=1):
        if isinstance(v, bool) or not isinstance(v, int) or v < 0 or v > 4:
            raise ValueError(f"PSS-4 item {idx} must be an integer in 0..4, got {v!r}.")

    total = vals[0] + (4 - vals[1]) + (4 - vals[2]) + vals[3]
    label, color = get_stress_severity_label(total)
    return {
        "total": total,
        "mode": mode,
        "band": label,
        "color": color,
        "band_note": "App-defined band (wellbeing screening, not a diagnosis)",
    }


def calculate_pss4_score(responses: dict) -> int:
    """Calculates total PSS-4 score from user responses dict, raising ValueError on invalid input."""
    return score_pss4(responses, mode="state")["total"]


def get_stress_severity_label(score: int) -> tuple:
    """
    Returns severity level text and color badge for a given PSS-4 score.
    """
    if score >= 14:
        return ("Severe Stress Level", "#E74C3C")
    elif score >= 10:
        return ("High Stress Level", "#E67E22")
    elif score >= 6:
        return ("Moderate Stress Level", "#F1C40F")
    else:
        return ("Low / Normal Stress Level", "#2ECC71")


EMOTION_MCQ_OPTIONS = [
    "Sadness",
    "Fear",
    "Anger",
    "Joy",
    "Surprise",
    "Disgust",
    "Neutral"
]

GENDER_OPTIONS = [
    "Female",
    "Male",
    "Non-binary",
    "Prefer not to say"
]

STREAM_OPTIONS = [
    "Engineering / Tech",
    "Medical / Healthcare",
    "Arts / Humanities",
    "Commerce / Business",
    "Law",
    "Basic Sciences",
    "Other"
]

CITY_TIER_OPTIONS = [
    "Metro City (Tier 1)",
    "Tier 2 City",
    "Tier 3 City",
    "Rural / Town"
]

WOULD_USE_AGAIN_OPTIONS = [
    "Yes, definitely",
    "Yes, maybe",
    "No"
]
