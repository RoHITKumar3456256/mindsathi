"""
MindSaathi Visual Pathway & Roadmap Generator
Generates visual SVG step-by-step guidance diagrams and roadmaps
for stress relief, exam anxiety, career planning, emotional recovery, and mindfulness.
"""

import html
import re
from modules.text_normalizer import normalize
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


_REQUEST_NOUNS = (r"pathway|pathways|path|roadmap|road map|steps?|step by step|plan|routine|guide|guidance|flowchart|"
                  r"rasta|raasta|tarika|kadam|sprint|protocol|checklist|schedule|timetable|strategy")
_REQUEST_VERBS = (r"show|give|make|create|build|need|want|share|send|suggest|provide|draw|design|prepare|"
                  r"batao|bata|bataiye|bataye|dikhao|dikha|dikhaiye|bana|banao|banaiye|chahiye|de do|dedo|do|dijiye|"
                  r"help me with|help me make|help me build|help me plan|can you|could you|please|pls|plz")

_TOPIC_KEYWORDS = {
    "exam":    (r"exam|exams|test|tests|padhai|study|studying|marks|paper|papers|viva|revision|revise|syllabus|"
                r"backlog|backlogs|endsem|midsem|semester|jee|neet|upsc|gate", 1.0),
    "career":  (r"career|placement|placements|job|jobs|internship|interview|interviews|resume|cv|naukri|naukari|"
                r"campus drive|offer letter|linkedin|hiring|recruiter|package|salary", 1.0),
    "sleep":   (r"sleep|nind|neend|insomnia|night|so nahi|sona|sone|bedtime|nightmare|nightmares|raat", 1.0),
    "focus":   (r"focus|procrastin\w*|taldol|taalna|taal|dhyan|concentrat\w*|distract\w*|motivation|productive|"
                r"productivity|lazy|aalas|aalsi|mann nahi lagta|man nahi lagta|phone addiction|screen time", 1.0),
    "breakup": (r"breakup|break up|heartbreak|heartbroken|relationship|dhokha|judai|ex|girlfriend|boyfriend|gf|bf|"
                r"crush|rejected me|dumped|pyaar|pyar|love life", 1.0),
    "burnout": (r"burnout|burn out|burnt out|exhaust\w*|thak|thaka|thaki|thakaan|tired|recharge|drained|overwork\w*|"
                r"no energy|energy nahi|break chahiye", 1.0),
    "anxiety": (r"anxiety|anxious|panic|stress|stressed|tension|ghabrahat|ghabra\w*|darr|nervous|overthink\w*|"
                r"worry|worried|chinta|grounding|ground\w*|calm down|calm|relax|breathing", 0.6),
}
_TOPIC_RX = {k: (re.compile(r"\b(" + v[0] + r")\b"), v[1]) for k, v in _TOPIC_KEYWORDS.items()}
_REQ_NOUN_RX = re.compile(r"\b(" + _REQUEST_NOUNS + r")\b")
_REQ_VERB_RX = re.compile(r"\b(" + _REQUEST_VERBS + r")\b")
# an idle statement such as "I have a plan to go out tonight" must not trigger a pathway
_IDLE_PLAN_RX = re.compile(r"\bplan(s|ning|ned)? to\b|\bmade a plan\b|\bplans? (for|with) (my |our )?(friends|family|weekend)\b|"
                           r"\b(thanks|thank you|shukriya|dhanyavaad|helpful|helped|useful|accha tha|achha tha)\b.{0,40}\b(roadmap|plan|pathway|steps)\b|"
                           r"\b(roadmap|plan|pathway|steps)\b.{0,40}\b(helpful|helped|useful|thanks|thank you|accha tha|achha tha|earlier|yesterday)\b|"
                           r"\b(i|we|he|she|they)\s+(have|had|made|got|am making|are making)\s+(a|the|my|our)\s+plan\b|"
                           r"\bplan to (go|meet|visit|watch|play|eat|hang)\b|\bguide me to\b|\bguide to (the )?(library|canteen|hostel|class)\b|"
                           r"\bsteps? (of|on) the (stairs|staircase|building)\b")


def _topic_scores(msg: str) -> dict:
    scores = {}
    for topic, (rx, w) in _TOPIC_RX.items():
        hits = rx.findall(msg)
        if hits:
            scores[topic] = w * len(set(hits))
    # topic word right next to a request noun ("sleep routine", "exam plan") is the strongest signal
    for topic, (rx, w) in _TOPIC_RX.items():
        for m in rx.finditer(msg):
            window = msg[max(0, m.start() - 25): m.end() + 25]
            if _REQ_NOUN_RX.search(window):
                scores[topic] = scores.get(topic, 0) + 2.0
    return scores


def detect_pathway_candidates(user_message: str) -> list:
    """Ranked list of (topic, score) for a message that asks for a pathway; [] if it does not."""
    if not user_message:
        return []
    msg = normalize(user_message, canon_hinglish=False)
    if _IDLE_PLAN_RX.search(msg):
        return []
    explicit = re.search(r"\b(pathway|pathways|roadmap|road map|flowchart|step by step|kaise karu|kaise karun|how to prepare)\b", msg)
    has_noun = _REQ_NOUN_RX.search(msg)
    has_verb = _REQ_VERB_RX.search(msg)
    scores = _topic_scores(msg)
    if not (explicit or (has_noun and has_verb) or (has_noun and scores)):
        return []
    return sorted(scores.items(), key=lambda kv: -kv[1])


def detect_pathway_intent(user_message: str) -> Optional[str]:
    """
    Decide whether the student is asking for a visual pathway and which one.

    Returns a topic key ('exam', 'career', 'sleep', 'focus', 'breakup', 'burnout', 'anxiety'),
    the string 'clarify' when a pathway is clearly requested but no topic can be inferred
    (the UI should ask which topic), or None when no pathway was requested.
    """
    cands = detect_pathway_candidates(user_message)
    if cands:
        return cands[0][0]
    msg = normalize(user_message or "", canon_hinglish=False)
    if not msg or _IDLE_PLAN_RX.search(msg):
        return None
    explicit = re.search(r"\b(pathway|pathways|roadmap|road map|flowchart|step by step)\b", msg)
    has_noun = re.search(r"\b(plan|steps?|guide|routine|rasta|raasta|tarika|kadam)\b", msg)
    has_verb = _REQ_VERB_RX.search(msg)
    if explicit or (has_noun and has_verb and re.search(r"\b(batao|bata|dikhao|bana|banao|chahiye|show|give|make|need|want)\b", msg)):
        return "clarify"
    return None


PATHWAY_TOPIC_MENU = (
    "Main aapke liye ek step-by-step pathway bana sakta hoon. Kis topic par chahiye: exam stress, career/placement, "
    "neend, focus, breakup, burnout, ya anxiety grounding?"
)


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

