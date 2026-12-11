"""
MindSaathi Visual Pathway & Roadmap Generator
Generates visual SVG step-by-step guidance diagrams and roadmaps
for stress relief, exam anxiety, career planning, emotional recovery, and mindfulness.
"""

import html
from typing import List, Dict, Optional, Tuple


def _xml_escape(text: str) -> str:
    """Escapes special XML/SVG characters so the XML parser never crashes."""
    return html.escape(str(text), quote=True)


PATHWAY_TEMPLATES = {
    "exam": {
        "title": "📚 5-Step Exam Anxiety Recovery Pathway",
        "description": "Evidence-based CBT protocol to calm exam nerves and optimize focus",
        "steps": [
            ("Step 1: Grounding and Reset", "4-7-8 Breathing to calm the sympathetic nervous system.", "🧘"),
            ("Step 2: Micro-Chunking", "Break syllabus into 25-minute Pomodoro sprints.", "⏱️"),
            ("Step 3: Active Recall", "Test memory with flashcards instead of passive reading.", "🧠"),
            ("Step 4: Energy Management", "Hydrate, light walking, and 7 hours protected sleep.", "⚡"),
            ("Step 5: Exam Day Anchoring", "Positive self-talk: My worth is not defined by one score.", "🌟")
        ]
    },
    "anxiety": {
        "title": "🌿 5-4-3-2-1 Sensory Grounding Pathway",
        "description": "Fast neuro-somatic reset to dissolve acute panic and anxiety spirals",
        "steps": [
            ("Step 1: 5 Things You See", "Look around and name 5 specific objects in your room.", "👀"),
            ("Step 2: 4 Things You Feel", "Touch your desk, feet on floor, cool air on skin.", "✋"),
            ("Step 3: 3 Things You Hear", "Listen for distant traffic, fan hum, or birds outside.", "👂"),
            ("Step 4: 2 Things You Smell", "Notice coffee aroma, fresh pencil, or your clothing.", "👃"),
            ("Step 5: 1 Thing You Taste", "Sip cold water or focus on the clean breath in your mouth.", "👅")
        ]
    },
    "career": {
        "title": "🚀 Placement and Career Clarity Roadmap",
        "description": "Structured steps to overcome career paralysis and job search anxiety",
        "steps": [
            ("Step 1: Core Strength Audit", "Identify 3 skills you genuinely enjoy and are good at.", "🎯"),
            ("Step 2: Resume and Proof of Work", "Build 2 clean portfolio projects that showcase impact.", "💻"),
            ("Step 3: Network and Outreach", "Connect with 5 alumni on LinkedIn for coffee chats.", "🤝"),
            ("Step 4: Mock Interview Reps", "Practice technical and behavioral questions out loud.", "🗣️"),
            ("Step 5: Mindset Calibration", "Rejection is redirection — every interview is valuable data.", "🛡️")
        ]
    },
    "sleep": {
        "title": "🌙 Sleep and De-Stress Night Routine Pathway",
        "description": "Sleep hygiene protocol to turn off a racing mind at night",
        "steps": [
            ("Step 1: Digital Sunset (T - 60m)", "Turn off screens or switch to ultra-warm night shift.", "📵"),
            ("Step 2: Brain Dump Journaling", "Write down all racing thoughts on paper to clear RAM.", "📝"),
            ("Step 3: Temperature Drop", "Take a warm shower or wash face to trigger melatonin.", "☕"),
            ("Step 4: Progressive Relaxation", "Tense and release toes to forehead slowly in bed.", "🛏️"),
            ("Step 5: Deep Delta Sleep", "Allow your brain to repair and synthesize memories.", "✨")
        ]
    },
    "focus": {
        "title": "🎯 Anti-Procrastination and Focus Sprint Pathway",
        "description": "Beat dopamine overload and executive dysfunction",
        "steps": [
            ("Step 1: 2-Minute Rule", "Just start for 120 seconds — starting breaks inertia.", "⚡"),
            ("Step 2: Single-Task Shield", "Close all browser tabs except the current task.", "🛡️"),
            ("Step 3: 25/5 Pomodoro Cycle", "25 minutes intense focus, then 5 minutes screen-free break.", "⏱️"),
            ("Step 4: Dopamine Reward", "Reward your brain with green tea or music after 2 cycles.", "☕"),
            ("Step 5: Daily Victory Log", "Write down 3 things you finished today.", "🏆")
        ]
    },
    "breakup": {
        "title": "💔 Emotional Healing and Heartbreak Pathway",
        "description": "Gentle, self-compassionate recovery after a relationship ends",
        "steps": [
            ("Step 1: Safe Expression", "Let yourself cry and feel without self-judgment.", "🌧️"),
            ("Step 2: Digital Detox", "Mute/archive chats and photos to give your heart space.", "📱"),
            ("Step 3: Reconnecting with Self", "Spend time on hobbies you set aside during the relationship.", "🎨"),
            ("Step 4: Circle of Support", "Talk to 1-2 trusted friends or your MindSaathi companion.", "🫂"),
            ("Step 5: Future Re-imagining", "You are whole on your own. New beginnings await.", "🌅")
        ]
    },
    "burnout": {
        "title": "🔋 Academic Burnout and Nervous System Recharge",
        "description": "Rebuild mental stamina after prolonged semester exhaustion",
        "steps": [
            ("Step 1: Radical Rest Day", "One full day with zero guilt and zero academic study.", "🛋️"),
            ("Step 2: Boundary Setting", "Learn to say 'No' to non-essential commitments.", "🛑"),
            ("Step 3: Nature Immersion", "20 minutes morning sunlight and bare-foot grounding.", "🌳"),
            ("Step 4: Micro-Pacing", "Cut study hours by 30% and focus on high-yield tasks.", "⚖️"),
            ("Step 5: Joy Spark", "Do one silly, fun activity just for the joy of it.", "🎈")
        ]
    }
}


def detect_pathway_intent(user_message: str) -> Optional[str]:
    """Detects if user is asking for a pathway, roadmap, or step-by-step guidance."""
    msg = user_message.lower()
    triggers = [
        "path", "roadmap", "rasta", "kadam", "steps", "plan", "road map",
        "guide", "flowchart", "tarika", "kaise karu", "how to prepare",
        "grounding", "batao", "dikhao", "solution", "sprint"
    ]
    if not any(t in msg for t in triggers):
        return None
    
    if any(k in msg for k in ["exam", "test", "padhai", "study", "marks", "paper"]):
        return "exam"
    elif any(k in msg for k in ["career", "placement", "job", "internship", "interview", "resume"]):
        return "career"
    elif any(k in msg for k in ["sleep", "nind", "insomnia", "night", "so nahi", "neend"]):
        return "sleep"
    elif any(k in msg for k in ["focus", "procrastin", "taldol", "dhyan", "concentrat"]):
        return "focus"
    elif any(k in msg for k in ["breakup", "heartbreak", "relationship", "dhokha", "judai"]):
        return "breakup"
    elif any(k in msg for k in ["burnout", "exhaust", "thak", "tired", "recharge"]):
        return "burnout"
    else:
        return "anxiety"


def render_visual_pathway_svg(pathway_type: str = "exam") -> str:
    """
    Renders a high-tech modern visual pathway roadmap SVG
    with connected glowing nodes and step checkpoints.
    Safe against XML parse errors with strict HTML/XML escaping.
    """
    template = PATHWAY_TEMPLATES.get(pathway_type, PATHWAY_TEMPLATES["exam"])
    title = _xml_escape(template["title"])
    desc = _xml_escape(template.get("description", "Visual Step-by-Step Navigation for MindSaathi"))
    steps = template["steps"]

    card_h = 76
    gap = 20
    total_h = 95 + len(steps) * (card_h + gap) + 30
    width = 680

    svg_parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {total_h}" width="100%" height="{total_h}" style="border-radius:18px;background:linear-gradient(180deg,#0e1020 0%,#090a14 100%);border:1px solid rgba(155,89,245,0.3);margin:14px 0;box-shadow:0 8px 32px rgba(0,0,0,0.4);">',
        '<defs>',
        '  <linearGradient id="pathGrad" x1="0%" y1="0%" x2="0%" y2="100%">',
        '    <stop offset="0%" stop-color="#00F5D4"/>',
        '    <stop offset="50%" stop-color="#00BBF9"/>',
        '    <stop offset="100%" stop-color="#9B5DE5"/>',
        '  </linearGradient>',
        '  <filter id="glow">',
        '    <feGaussianBlur stdDeviation="3.5" result="coloredBlur"/>',
        '    <feMerge><feMergeNode in="coloredBlur"/><feMergeNode in="SourceGraphic"/></feMerge>',
        '  </filter>',
        '</defs>',
        f'<rect x="2" y="2" width="{width-4}" height="{total_h-4}" rx="16" fill="rgba(255,255,255,0.015)"/>',
        f'<text x="32" y="44" font-family="Inter, system-ui, sans-serif" font-size="18" font-weight="800" fill="#FFFFFF">{title}</text>',
        f'<text x="32" y="68" font-family="Inter, system-ui, sans-serif" font-size="12" font-weight="500" fill="#94A3B8">{desc}</text>',
    ]

    line_x = 52
    line_start_y = 110
    line_end_y = 110 + (len(steps) - 1) * (card_h + gap)
    svg_parts.append(
        f'<line x1="{line_x}" y1="{line_start_y}" x2="{line_x}" y2="{line_end_y}" stroke="url(#pathGrad)" stroke-width="4" stroke-linecap="round" filter="url(#glow)"/>'
    )

    for idx, (step_title, step_desc, icon) in enumerate(steps):
        y = 110 + idx * (card_h + gap)
        st_safe = _xml_escape(step_title)
        sd_safe = _xml_escape(step_desc)

        # Node circle
        svg_parts.append(
            f'<circle cx="{line_x}" cy="{y + card_h//2}" r="15" fill="#0e1020" stroke="#00F5D4" stroke-width="3" filter="url(#glow)"/>'
        )
        svg_parts.append(
            f'<text x="{line_x}" y="{y + card_h//2 + 5}" font-family="Inter, system-ui, sans-serif" font-size="11" font-weight="bold" fill="#00F5D4" text-anchor="middle">{idx+1}</text>'
        )

        card_x = line_x + 32
        card_w = width - card_x - 30
        svg_parts.append(
            f'<rect x="{card_x}" y="{y}" width="{card_w}" height="{card_h}" rx="12" fill="rgba(255,255,255,0.04)" stroke="rgba(155,89,245,0.22)"/>'
        )
        svg_parts.append(
            f'<text x="{card_x + 18}" y="{y + 28}" font-family="Inter, system-ui, sans-serif" font-size="14" font-weight="700" fill="#E2D9F9">{icon} {st_safe}</text>'
        )
        svg_parts.append(
            f'<text x="{card_x + 18}" y="{y + 52}" font-family="Inter, system-ui, sans-serif" font-size="12" font-weight="400" fill="#94A3B8">{sd_safe}</text>'
        )

    svg_parts.append('</svg>')
    return "".join(svg_parts)


def get_all_pathways() -> Dict[str, Dict]:
    """Returns all available pathway templates."""
    return PATHWAY_TEMPLATES


from dataclasses import dataclass, field
import re
from modules.text_norm import normalise

_REQUEST_VERBS = {
    "help", "guide", "plan", "roadmap", "pathway", "steps", "step", "show",
    "give", "suggest", "tips", "routine", "strategy", "batao", "dikhao",
    "madad", "kaise", "chahiye", "want", "need",
}

_EXPLICIT_PATHWAY_PHRASES = (
    "pathway", "roadmap", "step by step", "step-by-step", "cbt visual",
    "recovery plan", "grounding exercise", "night routine",
)

_TOPIC_KEYWORDS: Dict[str, Dict[str, float]] = {
    "exam": {"exam": 1.4, "test": 1.0, "paper": 1.0, "syllabus": 1.2, "padhai": 1.2, "study": 1.0, "marks": 1.0, "jee": 1.2, "neet": 1.2, "viva": 1.0},
    "anxiety": {"anxiety": 1.3, "anxious": 1.2, "panic": 1.3, "ghabrahat": 1.3, "darr": 1.1, "dar": 1.1, "nervous": 1.1, "grounding": 1.2, "overwhelmed": 1.1},
    "career": {"career": 1.3, "placement": 1.3, "job": 1.1, "interview": 1.2, "resume": 1.2, "internship": 1.2, "future": 0.9, "naukri": 1.2},
    "sleep": {"sleep": 1.3, "neend": 1.3, "insomnia": 1.3, "night": 0.9, "raat": 0.9, "bed": 0.8, "tired": 0.8, "exhausted": 0.9},
    "relationship": {"relationship": 1.3, "breakup": 1.3, "friend": 1.0, "friends": 1.0, "family": 1.1, "parents": 1.1, "ghar": 1.0, "mummy": 1.1, "papa": 1.1, "dost": 1.0},
    "motivation": {"motivation": 1.3, "procrastination": 1.3, "lazy": 1.0, "focus": 1.1, "distracted": 1.1, "mann": 0.9, "aarambh": 1.0},
    "mindfulness": {"mindfulness": 1.3, "meditation": 1.3, "breathe": 1.1, "breathing": 1.2, "calm": 1.0, "peace": 1.0, "relax": 1.1, "shanti": 1.1},
}


@dataclass
class PathwayDecision:
    key: Optional[str]
    confidence: float
    ask: bool = False
    buttons: List[str] = field(default_factory=list)
    secondary_key: Optional[str] = None


def route_pathway(text: str) -> PathwayDecision:
    """Route a message to a CBT pathway.

    v3 intent router first (needs a request word plus a topic, ignores idle phrases such as
    "plan to go out", returns "clarify" when a request has no topic); the v1.1 scorer supplies
    the confidence and a secondary topic for multi-topic messages.
    """
    v11 = _route_pathway_v11(text)
    try:
        from modules.pathway_intent import detect_pathway_intent
        intent = detect_pathway_intent(text)
    except Exception:
        return v11
    if intent == "clarify":
        return PathwayDecision(key=None, confidence=0.0, ask=True, buttons=list(PATHWAY_TEMPLATES.keys())[:7])
    if intent in PATHWAY_TEMPLATES:
        secondary = v11.secondary_key if v11.secondary_key != intent else None
        if secondary is None and v11.key and v11.key != intent and v11.key in PATHWAY_TEMPLATES:
            secondary = v11.key
        return PathwayDecision(key=intent, confidence=max(v11.confidence, 0.75), ask=False, secondary_key=secondary)
    # v3 said "no pathway". Only let the v1.1 scorer overrule it for an explicit help request
    # on a known topic (e.g. "help me with exam anxiety and sleep"), never for idle phrases
    # ("I plan to sleep early", "thanks for the roadmap", "a few steps away").
    norm = normalise(text)
    try:
        from modules.pathway_intent import _IDLE_PLAN_RX
        idle = bool(_IDLE_PLAN_RX.search(norm))
    except Exception:
        idle = False
    explicit_help = bool(re.search(r"\b(help me|guide me|give me|show me|tips (for|on)|how (do|can) i)\b", norm))
    if not idle and explicit_help and v11.key in PATHWAY_TEMPLATES and v11.confidence >= 0.5:
        return v11
    return PathwayDecision(key=None, confidence=0.0, ask=False)


def _route_pathway_v11(text: str) -> PathwayDecision:
    """Route a user message to a CBT pathway using request-verb + topic scoring."""
    norm = normalise(text)
    if not norm:
        return PathwayDecision(key=None, confidence=0.0, ask=False)

    tokens = set(norm.split())
    has_request_verb = bool(tokens & _REQUEST_VERBS)
    has_explicit_phrase = any(p in norm for p in _EXPLICIT_PATHWAY_PHRASES)

    if not has_request_verb and not has_explicit_phrase:
        return PathwayDecision(key=None, confidence=0.0, ask=False)

    topic_scores: Dict[str, float] = {}
    for topic, kw_map in _TOPIC_KEYWORDS.items():
        if topic not in PATHWAY_TEMPLATES and topic not in ("relationship", "motivation", "mindfulness"):
            continue
        s = 0.0
        for kw, w in kw_map.items():
            if re.search(rf"\b{re.escape(kw)}\b", norm):
                s += w
        if s > 0:
            topic_scores[topic] = s

    if not topic_scores:
        # Request verb or explicit pathway phrase with no topic -> clarifying question with 7 buttons
        if has_explicit_phrase or any(v in tokens for v in ("pathway", "roadmap", "tips", "routine", "steps")):
            return PathwayDecision(
                key=None,
                confidence=0.0,
                ask=True,
                buttons=list(PATHWAY_TEMPLATES.keys())[:7],
            )
        return PathwayDecision(key=None, confidence=0.0, ask=False)

    ranked = sorted(topic_scores.items(), key=lambda x: x[1], reverse=True)
    best_topic, best_topic_score = ranked[0]
    total_score = (1.0 if has_request_verb else 0.0) + best_topic_score + (2.0 if has_explicit_phrase else 0.0)

    if total_score < 2.0:
        return PathwayDecision(key=None, confidence=round(total_score / 4.0, 3), ask=False)

    secondary = ranked[1][0] if len(ranked) > 1 and ranked[1][1] >= 1.0 else None
    return PathwayDecision(
        key=best_topic,
        confidence=round(min(1.0, total_score / 4.0), 3),
        ask=False,
        secondary_key=secondary,
    )

