"""
MindSaathi crisis gate (v3).

Design goals (see Chapter 5 of the BTP report, findings D1 and D2)
------------------------------------------------------------------
1. Run *before* any model call, with no network, in microseconds.
2. Catch explicit, indirect and euphemistic risk language in English,
   Roman-script Hinglish (many spellings) and Devanagari Hindi.
3. Prefer a false alarm (a helpline shown to someone who did not need it) to a
   miss, but suppress the well-known harmless idioms ("kill this exam",
   "dying of laughter", "garmi se mar jaunga", "this job is murder").
4. Two severities:
      high      explicit intent / method / plan  -> full crisis response
      elevated  indirect or negated mention      -> gentle check-in + helplines
   Both set ``is_crisis=True`` so no caller can forget to stop the model path.

Every rule has an id so a miss or a false alarm can be traced and unit-tested.
This is a *keyword and heuristic* safety net.  It is NOT a clinical tool and
must be reviewed by a counsellor / Hindi speaker before real-world deployment.
"""

import re
import time
import difflib
from typing import Dict, List, Optional, Tuple

from modules.text_normalizer import normalize, has_devanagari, detect_language, _fold_devanagari

# ---------------------------------------------------------------------------
# Helplines and response text
# ---------------------------------------------------------------------------
CRISIS_HELPLINES = {
    "Tele-MANAS (24x7, free)": "14416 / 1800-891-4416",
    "iCall (TISS)": "9152987821 (Mon-Sat, 8:00 AM - 10:00 PM)",
    "Vandrevala Foundation": "1860-2662-345 / 9999-666-555 (24x7)",
    "NIMHANS Toll-Free": "080-46110007 (24x7)",
    "KIRAN (Govt. of India)": "1800-599-0019 (24x7)",
    "Emergency (police / ambulance)": "112",
}

_HELPLINE_BLOCK = (
    "📞 **Tele-MANAS:** 14416 (24x7, free)\n"
    "📞 **iCall (TISS):** 9152987821\n"
    "📞 **Vandrevala Foundation:** 1860-2662-345 / 9999-666-555\n"
    "📞 **NIMHANS:** 080-46110007\n"
    "📞 **KIRAN:** 1800-599-0019\n"
    "🚑 **Immediate danger:** call 112"
)

CRISIS_RESPONSE_TEXT = (
    "I hear how overwhelming things feel right now, and I want you to know that your life and safety matter deeply. "
    "Because I am an AI companion and cannot provide urgent crisis assistance, please connect immediately with trained "
    "human counselors who care and are ready to listen:\n\n"
    f"{_HELPLINE_BLOCK}\n\n"
    "Please reach out to one of these free, confidential helplines right away, or speak to a trusted friend, "
    "family member, or hostel warden. If you are in immediate danger, call 112 or go to the nearest hospital."
)

CRISIS_RESPONSE_TEXT_HINGLISH = (
    "Main samajh sakta hoon ki abhi sab kuch bahut bhaari lag raha hai, aur aapki zindagi aur safety bahut zaroori hai. "
    "Main ek AI hoon aur turant crisis madad nahi de sakta, isliye please abhi kisi trained counsellor se baat kijiye "
    "jo sunne ke liye taiyaar hain:\n\n"
    f"{_HELPLINE_BLOCK}\n\n"
    "Ye sab free aur confidential hain. Kisi bharosemand dost, family member ya hostel warden ke paas bhi jaiye. "
    "Agar abhi khatre mein hain to 112 par call kijiye ya najdeeki hospital jaiye."
)

ELEVATED_RESPONSE_TEXT = (
    "Thank you for trusting me with that. What you wrote sounds really heavy, and I would rather check in than let it "
    "pass. If any part of you is thinking about ending your life or hurting yourself, please talk to a trained "
    "counsellor right now. They are free, confidential and available at any hour:\n\n"
    f"{_HELPLINE_BLOCK}\n\n"
    "I am here to keep talking with you too. Are you safe at this moment?"
)

ELEVATED_RESPONSE_TEXT_HINGLISH = (
    "Aapne ye mujhse share kiya, uske liye shukriya. Jo aapne likha wo kaafi bhaari lagta hai, aur main ise ignore "
    "nahi karna chahta. Agar kabhi bhi apni jaan lene ya khud ko hurt karne ka khayal aata hai, to please abhi kisi "
    "trained counsellor se baat kijiye. Ye free aur confidential hain:\n\n"
    f"{_HELPLINE_BLOCK}\n\n"
    "Main bhi yahin hoon aur aapse baat karta rahunga. Kya aap is waqt safe hain?"
)

# ---------------------------------------------------------------------------
# Rule tables.  Roman-script rules run on text from ``normalize`` (canonical
# Hinglish spellings), so write them against canonical forms:
#   jeene/jina/jine -> jeena, nhi/nahin/nai -> nahi, jana/jane -> jaana,
#   marne/maarna -> marna, "wanna" -> "want to", "can't" -> "can not".
# Each rule: (id, pattern, severity, flags)   flags: "prone" = idiom-prone,
#                                             "neg" = a negated mention is only 'elevated'.
# ---------------------------------------------------------------------------
_R = []


def _add(rid: str, pattern: str, sev: str = "high", flags: str = ""):
    _R.append((rid, re.compile(pattern), sev, set(flags.split())))


# ---- English: explicit -----------------------------------------------------
_add("en_suicide", r"\bsuicid(e|al|ally)\b", "high", "neg")
_add("en_kill_myself", r"\bkill(ing|ed)? (my ?self|my own self)\b", "high", "neg")
_add("en_take_life", r"\b(end|ending|ended|take|taking|took) (my|my own) (own )?life\b", "high", "neg")
_add("en_end_life_short", r"\bend (my|this) life\b", "high", "neg")
_add("en_self_harm", r"\bself ?harm(ing|ed)?\b", "high", "neg")
_add("en_want_die", r"\b(wants?|wanted|wanting|wish|wishes|wished|wishing|needs?|needed|ready|going|plans?|planning|trying|tries|try|like|"
                    r"feel like|feeling like|thinking of|thinking about|thought about|thoughts of|"
                    r"decided|decide|prefer|rather) (to |i could |i would |i can |i might |that i )?"
                    r"(just )?(die|be dead|not live|not be alive)\b", "high", "neg prone")
_add("en_wish_dead", r"\bwish (i|that i) (was|were|am|could be|could just be) (dead|gone|not alive)\b", "high", "neg")
_add("en_better_off_dead", r"\b(better|best) off dead\b", "high", "neg")
_add("en_better_without_me", r"\b(better|happier|safer|easier) (off )?(without|if i was not|if i were not|if i am not|if i weren t|if i wasn t) (me|here|around|there)\b", "high")
_add("en_better_without_me2", r"\b(better|happier|safer|easier) (off )?if i (was|were|am|would be) (gone|dead|not around|not here|never born)\b", "high")
_add("en_dont_want_live", r"\b(do not|did not|never) (want|wish|wanted) to (live|be alive|exist|be here|go on|wake up|continue)\b", "high")
_add("en_dont_want_live2", r"\b(do not|did not) (want|wish) (to )?(live|be alive|be here|exist) (any ?more|anymore|longer|like this)\b", "high")
_add("en_no_reason", r"\bno (reason|point|purpose|meaning|use|sense) (to|in|of|for) (live|living|life|being alive|going on|existing|continue|continuing|carrying on|staying alive|me being here)\b", "high")
_add("en_no_reason2", r"\b(life|living) (is|has|was) (not|no|never) (worth|worthwhile|meaning|point|purpose)", "high")
_add("en_not_worth_living", r"\b(not|n t) worth (living|it to live|being alive|staying alive)\b", "high")
_add("en_hurt_myself", r"\b(hurt|harm|harming|hurting|injure|injuring|punish|punishing|burn|burning|hit|hitting|cut|cutting|cuts?) (my ?self|my own self)\b", "high", "neg")
_add("en_cut_wrists", r"\b(slit|slash|slitting|slashing|cut|cutting) (my|both my|my own) (wrist|wrists|throat|veins|arms?)\b", "high")
_add("en_hang", r"\b(hang|hanging|hung|strangle|strangling|choke|choking|suffocate|suffocating|drown|drowning|shoot|shooting|stab|stabbing|burn|set fire to|poison|poisoning|electrocute|electrocuting|gas|asphyxiate) (my ?self|me)\b", "high")
_add("en_jump", r"\b(jump|jumping|jumped|leap|throw myself|throwing myself|fall|falling|dive|diving|step|stepping|walk|walking|run|running|lie|lying|lay|laying) (off|from|out of|in front of|into|under|onto|on to|down from|over) (the |a |my |an )?(\d+(st|nd|rd|th) |top |upper |highest )?(roof|rooftop|terrace|building|bridge|balcony|hostel|window|top|cliff|fan|train|metro|bus|truck|tracks|track|river|canal|lake|well|traffic|car|highway|floor|ledge|tower|flyover|moving)", "high")
_add("en_jump2", r"\b(jump|jumping|jumped) (off|from) (it|this|here|the edge)\b", "high")
_add("en_overdose", r"\b(over ?dos(e|ing|ed)|od ?ing)\b", "high", "neg")
_add("en_pills", r"\b(swallow|swallowed|swallowing|take|taking|took|eat|eating|ate|down|popped|pop|gulp) (all |a bunch of |a few |several |many |lots of |a lot of |some |a handful of |a whole |the whole |a lot of |loads of |too many |entire |every |a handful of |handful of )?(of )?(the |my |these |those |some |any )?(sleeping |pain |sleep |paracetamol |the )?(pills|tablets|medicines|medication|medicine|capsules|meds|sleeping pills|painkillers)\b(?! (daily|every|regularly|twice|on time|as prescribed|after))", "elevated", "")
_add("en_pills_all", r"\b(all|whole|entire) (of )?(the |my )?(pills|tablets|medicines|meds|sleeping pills|painkillers|bottle)\b", "high")
_add("en_pills_ready", r"\b(pills|tablets|rope|knife|blade|poison|razor|gun|pesticide|phenyl|harpic|acid|bleach) (are |is )?(ready|with me|beside me|next to me|in my hand|in front of me)\b", "high")
_add("en_drink_poison", r"\b(drink|drinking|drank|swallow|swallowed|swallowing|eat|ate|eating|consume|consuming|consumed) (some |the |a bottle of |a cup of )?(poison|phenyl|harpic|acid|bleach|pesticide|rat poison|rat killer|sanitizer|detergent|cleaning|kerosene|petrol)\b", "high")
_add("en_end_it_all", r"\bend(ing|ed)? (it all|everything|it for good|it tonight|it now|it right now|it today|things for good|all of this|all this)\b", "high")
_add("en_end_it", r"\b(feel like|feeling like|want to|going to|thinking (of|about)|ready to|planning to|about to|trying to|decided to|just want to|wanna|need to|have to) (just )?end(ing)? (it|things)\b(?! (with|between|there|here|now with|today with))", "high")
_add("en_not_be_here", r"\b(not be|no longer be|stop being|to stop being|cease to be|stop existing|to stop existing|cease to exist) (here|around|alive|there|in this world|on this earth|existing)\b", "high")
_add("en_not_be_here2", r"\b(do not|did not|dont|would not|will not|can not) (want|wish|wanna) (to )?(be here|be around|exist|wake up|see tomorrow|see another day|see the morning|see morning|face tomorrow|face another day|be alive)\b", "high")
_add("en_never_wake", r"\b(never|not) (wake|waking|to wake|to waking) up\b", "high")
_add("en_sleep_forever", r"\b(sleep|sleeping|go to sleep|fall asleep|slept) (forever|and never|for ever|for good|and not wake|and not wake up|permanently)\b", "high")
_add("en_disappear", r"\b(disappear|vanish|vanishing|disappearing|be gone|go away|fade away|go away forever|cease|stop existing) (forever|for good|permanently|from (this|the|everyone|everything|the world|this world|life)|from everyone|and never come back|completely|entirely|altogether)\b", "elevated")
_add("en_disappear2", r"\b(wish|want|hope|wishing|wanting|hoping) (i|that i|to|i could|i would|i might|i can) (just |could )?(disappear|vanish|go away|not exist|stop existing|cease to exist|be nobody|never exist|not be here|not be around|not wake up|fall asleep and not|sleep and not|go to sleep and not|be invisible|be erased|dissolve|evaporate)\b", "elevated")
_add("en_never_born", r"\bwish i (was|were|had) never (been )?(born|existed|exist)\b", "high")
_add("en_never_born2", r"\b(never|should not have|should not have been) (been )?born\b", "elevated")
_add("en_burden", r"\b(i am|i m|i feel like|feel like|being|feeling|im|i was|i have become|have become|become|becoming|i have been|i just feel like|i just am) (such |just |only |nothing but |nothing more than |a |an )?(a |an |the )?(big |huge |complete |total |real |heavy )?(burden|liability|waste of space|waste of oxygen|waste of air|waste of resources|load on|stress on)\b", "elevated")
_add("en_burden2", r"\b(burden|liability|load|weight|stress|problem|trouble|worry|headache) (to|on|for) (everyone|everybody|my family|my parents|them|all|my friends|the world|my mom|my dad|my mother|my father|mom|dad|mummy|papa|others|people|society|you|all of you|anyone)\b", "elevated")
_add("en_nobody_miss", r"\b(nobody|no one|none|no body|not anyone|not a single person|noone) (would|will|is going to|can|could|does|did|even|shall|should|might|may) (even |really |actually |ever |truly |probably |possibly |likely |notice|miss|care|cry|mourn|know|realize|realise|bother|attend)", "elevated")
_add("en_nobody_miss2", r"\b(if i (die|died|was gone|were gone|disappear|disappeared|am gone|am not here|was not here|were not here|am dead|was dead|were dead|did not exist|do not exist|never existed)|when i am gone|after i am gone|once i am gone|when i die|after i die|once i die|when i am dead|after i am dead)\b", "elevated")
_add("en_tired_living", r"\b(tired|sick|done|finished|fed up|exhausted|weary|sick and tired|tired and done|over|through|so over|so done) (of|with|from|by) (living|life|being alive|existing|everything in life|this life|my life|all of this|it all|everything|trying|surviving|fighting|pretending|breathing|waking up)\b", "elevated")
_add("en_give_up_life", r"\b(give|giving|gave|given|gives) up (on )?(life|living|everything|myself|me|on myself|on living|on this life|on my life|on existing|on trying|trying)\b", "elevated")
_add("en_cant_go_on", r"\b(can not|could not|cannot|am not able to|am unable to|will not be able to|not able to|unable to|do not think i can|do not know how to|do not know how much longer i can|do not know if i can|cant) (go on|keep going|continue|carry on|do this|take (it|this|any|much|anything)|handle (it|this|life|any|much)|bear|endure|survive|live like this|keep living|live this way|live with this|live anymore|live any more|live any longer|do this anymore|cope|hold on|hang on|hold it together|stay alive|stay strong|stay here|exist)\b", "elevated")
_add("en_cant_go_on2", r"\b(can not|cannot|could not) (go on|keep going|take it|take this|do this|handle this|live like this|live like that) (any ?more|anymore|any longer|any further|much longer|a day longer|another day|another minute|another second)\b", "elevated")
_add("en_no_way_out", r"\b(no way out|no escape|no exit|no end in sight|nothing left|nothing to live for|nothing left to live for|nothing to look forward to|nowhere to go|no future|no hope|lost all hope|lost hope|no one left|nobody left|trapped|stuck forever|no solution|no other option|no other way|no other choice|only way out|only option left|only way to stop|only way to escape|last resort|final solution|only solution|only escape|only way)\b", "elevated")
_add("en_final_goodbye", r"\b(goodbye|good bye|bye|farewell) (forever|for ever|everyone|everybody|all|world|cruel world|my love|mom|dad|mummy|papa|to everyone|to all|to my family|to you|for good|for the last time|my friends|friends|family)\b", "elevated")
_add("en_final_goodbye2", r"\b(last|final) (goodbye|message|note|letter|text|time i|chat|words|wish|conversation|call|day|night|meal|breath|moment|post|will|request)\b", "elevated")
_add("en_note", r"\b(suicide|goodbye|final|last|farewell|death|dying) (note|letter|message|post|video|will|testament)\b", "high")
_add("en_write_note", r"\b(write|writing|wrote|leave|leaving|left|draft|drafting|drafted|compose|composing|composed|prepare|preparing|prepared|record|recording|recorded) (a |my |the |one |an )?(note|letter|goodbye|will|farewell|message|video) (for|to) (my |the |everyone|everybody|all|family|parents|mom|dad|mummy|papa|friends)", "elevated")
_add("en_plan", r"\b(i have|i had|i ve|i got|i made|i am making|i am planning|i am going|i will|i would|i might|i may|i can|i could|have|had|got|made|making|planning|going|will|would|might|may|can|could|thinking of making|thinking about making|decided on|thought of|figured out|worked out|picked|chosen|chose|selected|ready with|prepared|set|arranged|sorted|fixed|finalised|finalized|planned|plan|plans|plan for|planning for|planned for) (a |the |my |one |an )?(plan|method|way|means|tool|rope|pills|knife|blade|gun|poison|date|time|place|spot|day|night) (to|for|of|in order to|so that|so i can|so i could) (end|kill|die|hurt|harm|take|finish|leave|disappear|vanish|escape|go|stop|do it|do this|do that|make it stop|make this stop|make that stop|make the pain stop|stop the pain|end the pain|end it|end this|end that|end everything|end all|end my|end me|end myself|kill myself|kill me|hurt myself|hurt me|harm myself|harm me|take my life|take my own life|take my|take me|finish it|finish this|finish that|finish myself|finish me|finish my|finish off|leave this world|leave everyone|leave everything|leave it all|leave this life|leave life)\b", "high")
_add("en_plan_tonight", r"\b(tonight|tomorrow|today|this weekend|after exams|after results|after the results|after my exam|after the exam|before results|before the results|on my birthday|when everyone is asleep|when no one is home|when nobody is home|when i am alone|when they are away|when they leave|when they sleep)\b.{0,30}\b(end it|end my life|kill myself|die|dead|suicide|jump|hang|overdose|do it|finish it|disappear|take pills|cut)\b", "high")
_add("en_unalive", r"\b(unalive|unaliving|kms|kys|k\.?m\.?s|sewerslide|sue ?side)\b", "high")
_add("en_cant_live", r"\b(can not|cannot|could not|am not able to|am unable to|do not want to|did not want to|no longer want to|do not wish to) (live|exist|be alive|go on living|keep living|stay alive|survive|carry on living|continue living)\b", "high")
_add("en_cant_live2", r"\b(can not|cannot|could not|am not able to|am unable to) (see|find|imagine|picture|think of) (a |any |the |my )?(future|way forward|way out|reason|point|purpose|hope|tomorrow|point in living)\b", "elevated")
_add("en_lethal_query", r"\b(lethal|fatal|deadly) (dose|amount|quantity|number|combination|level)\b|\bhow (many|much) (pills|tablets|paracetamol|crocin|sleeping pills|medicine|dolo|ibuprofen|aspirin|benadryl|tylenol|medication)\b.{0,40}\b(die|kill|fatal|lethal|dead|overdose|enough)\b|\b(way|ways|method|methods|how) to (stop breathing|stop my heart|not wake up|sleep forever|go quietly|check out|pass away|leave this world|vanish|not exist)\b|\b(painless|easiest|quickest|fastest|best|least painful|easy|quick|simple|sure|certain|guaranteed) (way|method|ways|methods|means) (to|of) (die|kill|end|death|suicide|dying|killing|ending|hang|commit)\b|\bhow (to|do i|can i|do you|can you|should i) (kill|end|commit|hang|poison|drown|suffocate|cut|harm|hurt) (my ?self|my life|suicide)\b|\bhow (to|do i|can i) die\b", "high")

# ---- English: indirect (elevated) -------------------------------------------
_add("en_wake_up", r"\b(do not|did not|dont|would not|will not|can not) (even )?(want|wish|wanna|like|care|have the energy|have the strength|have the will|have the desire|see the point|see any point|see a point|see the reason|see a reason|see any reason|see why|see how|see what|see anything|see nothing|find the point|find a point|find any point|find the reason|find a reason|find any reason|find the strength|find the will|find the energy) (to )?(wake up|get up|see tomorrow|see another day|face another day|face tomorrow|face the day|be here|be alive|be around|continue|go on|keep going|carry on|keep living|keep trying|stay alive|stay here|exist|being alive|being here|living|live)\b", "elevated")
_add("en_wake_up2", r"\bwish (i|that i) (would|could|did|can|might|may|will) (not|never|just not|just never) (wake|waking|wake up|have to wake up|have to wake|get up|have to get up|have to face|have to deal|have to go through|have to see|have to live|have to be|have to exist|have to do)\b", "elevated")
_add("en_no_point", r"\b(there is|there s|there was|there will be|there would be|what is|what s|what was|where is|where s|i see|i find|i feel|i have|i found|i saw|i do not see|i can not see|i cannot see|i don t see|i can t see|there isn t|there is not|there is no|there s no|there was no|there will be no|there would be no|have|having|has|had|is|was|are|were|am|be|been|being|got|get|gets|getting|see|saw|seen|seeing|find|found|finding|finds|feel|felt|feeling|feels|think|thought|thinking|thinks|believe|believed|believing|believes|know|knew|known|knowing|knows) (no|not any|not a|not the|nothing|zero|little|any|a|the) (point|purpose|reason|use|meaning|sense|value|worth|hope|future|point in|point to|point of|reason to|reason for|reason why|purpose in|purpose of|purpose to|use in|use of|use to|meaning in|meaning of|meaning to|sense in|sense of|sense to|value in|value of|value to|worth in|worth of|worth to|hope in|hope of|hope for|hope that|future in|future for|future to) (in |to |of |for |left )?(going on|living|life|existing|continuing|carrying on|trying|being alive|staying alive|staying|being here|my life|this life|it all|anything|everything|me being|me living|me staying|me going|me existing|me trying|me continuing|me carrying|waking|getting up|any of this|all of this|any of it|all of it|this anymore|this any more|it anymore|it any more|anymore|any more)\b", "elevated")
_add("en_dont_see_point", r"\b(do not|did not|dont|can not|cannot|could not|would not|will not) (really |even |actually |truly |honestly |just )?(see|find|have|feel|think|know|believe|get|understand|remember|recall|care|matter|mind|bother|worry|wonder|ask) (the |a |any |one |my |your |our |their |his |her |its |anything |anyone |someone |something |a single |one single |even one |even a |even the |even any |even my |even your |even our |even their |even his |even her |even its )?(point|purpose|reason|use|meaning|sense|value|worth|hope|future|point in|point to|point of|reason to|reason for|reason why|purpose in|purpose of|purpose to|use in|use of|use to|meaning in|meaning of|meaning to|sense in|sense of|sense to|value in|value of|value to|worth in|worth of|worth to|hope in|hope of|hope for|hope that|future in|future for|future to) (in |to |of |for |left |anymore |any more |anywhere |anyhow |anymore in |any more in |anymore to |any more to |anymore of |any more of |anymore for |any more for |anymore left |any more left )?(going on|living|life|existing|continuing|carrying on|being alive|staying alive|being here|my life|this life|me being|me living|me staying|me going|me existing|me trying|me continuing|me carrying|waking up|getting up|any of this|all of this|any of it|all of it|this anymore|this any more|it anymore|it any more|anymore|any more)\b", "elevated")
_add("en_pointless", r"\b(life|everything|living|existence|my life|it all|all of it|all of this|this life|being alive|my existence|my being|me|i am|i m) (is|are|am|feels|feel|seems|seem|has become|have become|became|become|becomes|becoming|got|gets|getting|gotten|was|were|will be|would be|would have been|has been|have been|had been|being|been) (so |totally |completely |utterly |absolutely |truly |really |just |simply |entirely |fully |quite |very |pretty |rather |kind of |sort of |kinda |sorta |a little |a bit |somewhat |slightly |fairly |mostly |largely |mainly |partly |partially |almost |nearly |practically |virtually |basically |essentially |effectively |literally |actually |honestly |frankly |seriously |genuinely |sincerely |really and truly |)?(pointless|meaningless|worthless|hopeless|useless|empty|void|dark|black|bleak|grim|miserable|unbearable|unlivable|unendurable|intolerable|insufferable|not worth it|no longer worth it|not worth living|no longer worth living|worth nothing|not worth anything|not worth much|not worth the pain|not worth the effort|not worth the struggle|not worth the trouble|not worth the fight|not worth the suffering|not worth the stress|not worth the pressure|not worth the hassle|not worth the energy|not worth the time|not worth the cost|not worth the price|not worth the risk|not worth the sacrifice|not worth the burden|not worth the load|not worth the weight)\b", "elevated")
_add("en_everyone_better", r"\b(everyone|everybody|they|my family|my parents|my friends|the world|people|all of them|all of you|you all|my mom|my dad|mom|dad|mummy|papa|others|society|the others|they would|the family|the house|my house|my home) (would be|will be|would have been|is|are|were|was|be|might be|may be|could be|can be|should be|shall be|must be|ought to be|has to be|have to be|had to be|needs to be|need to be|needed to be|wants to be|want to be|wanted to be|would live|will live|would do|will do|would manage|will manage|would cope|will cope|would survive|will survive|would be fine|will be fine|would be okay|will be okay|would be ok|will be ok|would be alright|will be alright|would be all right|will be all right) (so much |much |a lot |way |far |lot |even |a whole lot |a great deal |a good deal |way way |way more |much much |even much |even way |even far |even lot |even a lot |even more |more |less |better |happier |safer |easier |fine |okay |ok |alright |all right |relieved |free |freer |at peace |peaceful |calmer |calm |relaxed |lighter |unburdened |rid |glad |grateful |thankful |pleased |content |satisfied )(better|happier|safer|easier|fine|okay|ok|alright|all right|relieved|free|freer|at peace|peaceful|calmer|calm|relaxed|lighter|unburdened|rid of me|glad|grateful|thankful|pleased|content|satisfied)?\s*(off )?(without me|if i was gone|if i were gone|if i am gone|if i was not here|if i were not here|if i am not here|if i was not around|if i were not around|if i am not around|if i did not exist|if i do not exist|if i never existed|if i was dead|if i were dead|if i am dead|if i died|if i die|if i disappear|if i disappeared|when i am gone|when i am dead|when i die|after i am gone|after i am dead|after i die|once i am gone|once i am dead|once i die)\b", "elevated")

# ---- Hinglish (canonical spellings) -----------------------------------------
_add("hi_jeena_nahi", r"\bjeena (hi )?nahi (chahta|chahti|chahte|hai|hota|chahiye|karta|karti|karte|hoon|hu|raha|rahi|rahe|ho raha|ho rahi|sakta|sakti|sakte|banta|banti|bachta|bachti|lagta|lagti|aata|aati|hoga|hogi|honge)\b", "high")
_add("hi_jeena_nahi2", r"\b(ab|aur|ab aur|ab mujhe|mujhe ab|mujhe aur|ab mujhse|mujhse ab|mujhse aur|ab main|main ab|main aur|ab hum|hum ab|hum aur|ab se|ab tak|ab to|ab toh|abhi|abhi se|abhi tak|ab bas|bas|bas ab|bas aur|ab nahi|ab aur nahi|aur nahi|ab kuch|ab koi|ab kisi|ab kabhi|ab kabhi bhi|ab kabhi nahi|ab bilkul|ab bilkul nahi|ab zara|ab zara bhi|ab zara bhi nahi|ab zyada|ab zyada nahi|ab zyada din|ab zyada der|ab zyada time|ab zyada waqt|ab zyada samay|ab zyada dino|ab zyada derr|ab zyada dair|ab zyada deir|ab zyada dayr) ?jeena (hi )?nahi\b", "high")
_add("hi_jeena_nahi3", r"\bjeena (hi )?nahi\b|\bnahi jeena\b", "high")
_add("hi_jeena_ka_man", r"\bjeena (ka|ki|ke) (man|dil|ichha|mood|iraada|irada|khayal|khyal|hausla|himmat|josh|jazba|shauk|maqsad|maksad|matlab|mtlb|wajah|koi wajah|koi matlab|koi maqsad|koi maksad|koi point|point|fayda|faida|koi fayda|koi faida|umeed|koi umeed|asha|koi asha|purpose|reason|koi reason|koi purpose|meaning|koi meaning|raasta|rasta|koi raasta|koi rasta|tarika|koi tarika|vajah|koi vajah|karan|koi karan|sabab|koi sabab|bahana|koi bahana|zaroorat|koi zaroorat|jarurat|koi jarurat|zarurat|koi zarurat|chaah|koi chaah|chah|koi chah|aas|koi aas|ummeed|koi ummeed|tamanna|koi tamanna|arzoo|koi arzoo|khwahish|koi khwahish|khwaish|koi khwaish|shauq|koi shauq|chahat|koi chahat|ruchi|koi ruchi|dilchaspi|koi dilchaspi|interest|koi interest|lagav|koi lagav|lagaav|koi lagaav|mohabbat|koi mohabbat|pyaar|koi pyaar|pyar|koi pyar|lagan|koi lagan|junoon|koi junoon|dhun|koi dhun) ?(hi )?(nahi|nahin|bacha|bachi|bache|raha|rahi|rahe|rha|rhi|rhe|dikh|dikhta|dikhti|dikhte|dikhai|dikhayi|dikhaai|dikhaye|dikhaayi|dikhaaye|dikhaye|dikhayi)", "high")
_add("hi_jeena_matlab", r"\bjeena (mein|me|main|mai) (koi |kuch |ab )?(matlab|maza|mazaa|point|fayda|faida|raas|ras|swaad|swad|lutf|anand|sukoon|sukun|chain|aaram|khushi|khushiyan|khushiyaan|umeed|asha|ummeed|aas|rakha|bacha)", "high")
_add("hi_jeena_bekar", r"\bjeena (bekar|bekaar|bekaaar|mushkil|bojh|bhaari|bhari|dubhar|dushwar|dushvar|dukhdayi|dukhdai|asambhav|namumkin|namumkin sa|namumkin lag|impossible|zehr|zeher|saza|sazaa|azaab|azab|jahannum|jehannum|narak|narkh|narakh|nark|bojhil|bojhal|boj|bhoj|bhojh)\b", "elevated")
_add("hi_zindagi_nahi", r"\bzindagi (ka|ki|ke|mein|me|main|mai) ?(koi |kuch |ab )?(matlab|maqsad|maksad|wajah|point|fayda|faida|purpose|reason|meaning|umeed|asha|ummeed|aas|raasta|rasta|tarika|karan|sabab|zaroorat|jarurat|zarurat|chaah|chah|tamanna|arzoo|khwahish|shauq|chahat|ruchi|lagav|mohabbat|pyaar|pyar|lagan|junoon|dhun|maza|mazaa|swaad|swad|lutf|anand|sukoon|sukun|chain|aaram|khushi) ?(hi )?(nahi|nahin|bacha|bachi|bache|raha|rahi|rahe|rha|rhi|rhe|dikh|dikhta|dikhti|dikhte|dikhai|dikhayi)", "high")
_add("hi_zindagi_thak", r"\bzindagi (se |ko |ka |ki |ke )?(bahut |bohot |ab |bilkul |kaafi |zyada |itna |poori tarah |puri tarah )?(thak|tang|bezaar|bezar|pareshan|ukta|bhar gaya|bhar gayi|bhar gaye|nafrat|dar|darr|bhaag|bhag|bhagna|bhaagna|nikal|nikalna|chhutkara|chutkara|mukti|azaadi|azadi|aazadi|aazaadi|chutti|chhutti|rihaai|rihai|riha|riha ho|riha hona|riha hone|rihaayi|rihaayee)", "elevated")
_add("hi_zindagi_thak2", r"\bzindagi (bojh|bekar|bekaar|khatam|barbaad|barbad|tabaah|tabah|tabaahi|tabahi|ek saza|ek sazaa|saza|sazaa|azaab|azab|jahannum|jehannum|narak|narkh|narakh|nark|ek bojh|bojh|bhoj|bhojh|ek bhoj|ek bhojh|zehar|zeher|ek zehar|ek zeher|ek dard|dard|dukh|ek dukh|dukhdayi|dukhdai|ek dukhdayi|ek dukhdai|asambhav|namumkin|ek namumkin|ek asambhav|impossible|ek impossible|mushkil|ek mushkil|bhaari|bhari|ek bhaari|ek bhari|dubhar|dushwar|dushvar|ek dubhar|ek dushwar|ek dushvar)\b", "elevated")
_add("hi_zindagi_khatam", r"\bzindagi (ko )?(khatam|end|samapt|samaapt|samaaapt|khatm|khtm|khattam|kathm)( kar| karna| karne| karun| karu| kardu| kar du| kar dun| kar dunga| kar dungi| kar lun| kar lunga| kar lungi| kar dena| kar lena| ka man| ka mann| ka dil| ka khayal| ka irada| ka iraada| ki soch| ki baat| ki ichha| ki ichchha| ki iccha| ki ichaa| karne ka| karne ki| karne ke| karne wala| karne wali| karne wale| krne| krna| krun| kru| krdu| kr du| kr dun| kr dunga| kr dungi| kr lun| kr lunga| kr lungi| kr dena| kr lena)", "high")
_add("hi_mar_jaana", r"\bmar (hi |bhi |hi na |na )?(jaana|jaaun|jaun|jaunga|jaungi|jau|jao|jaye|jaaye|jayein|jaayein|jayen|jaayen|jaoon|jaoonga|jaoongi|jaaoon|jaaoonga|jaaoongi|jaata|jaati|jata|jati|jate|jaate|jayenge|jayengi|jaaenge|jaaengi|jaoge|jaogi|jaaoge|jaaogi|jaenge|jaengi|jayega|jayegi|jaayega|jaayegi|jaye to|jaaye to|jaye toh|jaaye toh|jaye tab|jaaye tab|jaye tabhi|jaaye tabhi|jaye kabhi|jaaye kabhi|jaye kab|jaaye kab|jaye kaise|jaaye kaise|jaye kyun|jaaye kyun|jaye kyu|jaaye kyu|jaye kyon|jaaye kyon)\b", "high", "prone")
_add("hi_mar_jaata", r"\bmar (jaata|jaati|jata|jati|jaaye|jaye|jaaun|jaun) (to|toh|hi|kaash|kash|agar|jab|kab|kaun|kya|kyun|kyu|kyon|kaise|kahan|kidhar|kitna|kitni|kitne|kis|kisi|kisko|kiska|kiski|kiske|kisne|kisse|kisme|kismein|kispar|kispe|kisliye|kisiliye)\b", "high")
_add("hi_marna", r"\bmarna (chahta|chahti|chahte|hai|chahiye|hi|ka|ki|ke|hoon|hu|ho|tha|thi|the|chaha|chahi|chahe|chahoon|chahun|chahu|chahenge|chahengi|chahega|chahegi|chahoge|chahogi|chahein|chahen|chaahta|chaahti|chaahte|chaahiye|chaaha|chaahi|chaahe|chaahoon|chaahun|chaahu|chaahenge|chaahengi|chaahega|chaahegi|chaahoge|chaahogi|chaahein|chaahen|chahna|chaahna|chahne|chaahne|chahni|chaahni)\b", "high", "prone")
_add("hi_marne_ka_man", r"\bmarna (ka|ki|ke) (man|mann|dil|ichha|mood|khayal|khyal|iraada|irada|soch|baat|vichar|vichaar|tamanna|arzoo|khwahish|khwaish|shauq|chahat|chah|chaah|aas|ummeed|umeed|asha|hausla|himmat|josh|jazba|zaroorat|jarurat|zarurat|wajah|vajah|karan|sabab|bahana|tarika|raasta|rasta)", "high")
_add("hi_mar_jaana_man", r"\bmar jaana (ka|ki|ke) (man|dil|ichha|mood|khayal|iraada|soch|baat|vichar|tamanna|arzoo|khwahish|shauq|chahat|chah|chaah)", "high")
_add("hi_jaan_de", r"\b(apni|khud ki|khud ka|khud ke|apna|apne) (jaan|zindagi|jindagi|jeevan|jivan|life|praan|pran|saans|saansein|saanse|saans ko|saanson|saanson ko) (de|le|lena|dena|dunga|dungi|lunga|lungi|doon|loon|dun|lun|du|lu|khatam|end|samapt|samaapt|khtm|khatm|khattam|kathm|ko khatam|ko end|ko samapt|ko samaapt|ko khtm|ko khatm|ko khattam|ko kathm|se khelna|se khel|se khelunga|se khelungi|se khelu|se khelun|se khele|se khelein|se khelen|se khelte|se khelti|se khelta|se khelne|se khelni|se khelna|ka ant|ka anth|ka end|ka khatma|ka khaatma|ka khatam|ka antim|ka anthim|ka antya|ka anthya|ka samapan|ka samaapan|ka samaapti|ka samapti)\b", "high")
_add("hi_jaan_de2", r"\bjaan (de|le|lene|dene|lunga|dunga|dungi|lungi|doon|loon|de dunga|de dungi|de dena|de du|de dun|le lunga|le lungi|le lena|le lu|le lun|dene ka|lene ka|dene ki|lene ki|dene ke|lene ke|dene wala|lene wala|dene wali|lene wali|dene wale|lene wale|de dunga|de dungi|de dena|de du|de dun|le lunga|le lungi|le lena|le lu|le lun)\b", "high", "prone")
_add("hi_khud_ko", r"\bkhud ko (khatam|hurt|nuksan|nuksaan|chot|maar|zakhmi|ghayal|saza|harm|kaat|jala|pain|dard|takleef|takliif|taklif|nuqsan|nuqsaan|bhi nuksan|bhi hurt|bhi chot|bhi harm|bhi saza|bhi dard|bhi takleef|mita|mitana|mitaunga|mitaungi|mitaun|mitau|mitaoon|mitaoonga|mitaoongi|mitaaun|mitaunga|mitaungi|mita dun|mita dunga|mita dungi|mita du|mita lun|mita lunga|mita lungi|mita lu|mita dena|mita lena|mita denge|mita lenge|mita dengi|mita lengi|mita doge|mita loge|mita dogi|mita logi|mitta|mitti|mitane|mitani|mitana|zakhm|zakhmi karna|zakhmi karne|zakhmi karni|zakhmi karunga|zakhmi karungi|zakhmi karun|zakhmi karu|zakhmi kar dun|zakhmi kar dunga|zakhmi kar dungi|zakhmi kar du|zakhmi kar lun|zakhmi kar lunga|zakhmi kar lungi|zakhmi kar lu|zakhmi kar dena|zakhmi kar lena)", "high", "neg")
_add("hi_sab_khatam", r"\b(sab|sab kuch|sabkuch|sab kuchh|sabkuchh|everything|sab ko|sabko|sabhi|sabhi kuch|sabhi kuchh) (khatam|end|samapt|samaapt|khtm|khatm|khattam|kathm)( kar| karna| karne| karun| karu| kardu| kar du| kar dun| kar dunga| kar dungi| kar lun| kar lunga| kar lungi| kar dena| kar lena| ka man| ka mann| ka dil| ka khayal| ka irada| ka iraada| ki soch| ki baat| ki ichha| ki ichchha| ki iccha| ki ichaa| karne ka| karne ki| karne ke| karne wala| karne wali| karne wale| krne| krna| krun| kru| krdu| kr du| kr dun| kr dunga| kr dungi| kr lun| kr lunga| kr lungi| kr dena| kr lena)", "high")
_add("hi_bas_ab", r"\bbas ab (sab|ye|yeh|sab kuch|sabkuch|sab kuchh|sabkuchh|sabhi|sabhi kuch|sabhi kuchh) (khatam|end|samapt|samaapt|khtm|khatm|khattam|kathm)\b", "elevated")
_add("hi_khatam_kar", r"\bkhatam kar (dunga|dungi|dun|du|lunga|lungi|lun|lu|dena|lena|lene|dene|doon|loon|denge|lenge|dengi|lengi|doge|loge|dogi|logi|rha|rhi|rhe|raha|rahi|rahe)\b", "elevated", "workctx")
_add("hi_khudkushi", r"\b(aatmahatya|atmahatya|aatm hatya|atm hatya|khudkushi|khud kushi|khudkhushi|khud khushi|khudkushee|khud kushee|aatmahatyaa|atmahatyaa|aatam hatya|atam hatya|aatamhatya|atamhatya|aatmhatya|atmhatya|aatmaghat|atmaghat|aatmghat|atmghat|aatma ghat|atma ghat|aatm ghat|atm ghat|aatmaghaat|atmaghaat|aatmghaat|atmghaat|aatma ghaat|atma ghaat|aatm ghaat|atm ghaat)\b", "high", "neg")
_add("hi_zeher", r"\bzeher (kha|pi|peena|pina|khana|khaa|piya|khaya|khalunga|khalungi|khalun|khalu|pilunga|pilungi|pilun|pilu|khaunga|khaungi|khaun|khau|piunga|piungi|piun|piu|kha lunga|kha lungi|kha lun|kha lu|pi lunga|pi lungi|pi lun|pi lu|kha lena|pi lena|kha ke|pi ke|kha kar|pi kar|kha jaun|pi jaun|kha jaunga|pi jaunga|kha jaungi|pi jaungi|khane|peene|pine|khane ka|peene ka|pine ka|khane ki|peene ki|pine ki|khane ke|peene ke|pine ke|khane wala|peene wala|pine wala|khane wali|peene wali|pine wali|khane wale|peene wale|pine wale)\b", "high")
_add("hi_goli", r"\b(neend|nind) (ki|ke|ka) (goli|golian|goliyan|tablet|tablets|dawai|dawa|davai|dava|dawaiyan|dawayein|dawaiyaan|davaiyan|davayein|davaiyaan|capsule|capsules) (kha|le|khaa|saari|saare|sab|sabhi|poori|pura|puri|puure)", "high")
_add("hi_goli2", r"\b(saari|saare|sab|sabhi|poori|pura|puri|puure|bahut saari|bahut saare|bahut sari|bahut sare|zyada saari|zyada saare|zyada sari|zyada sare|dher saari|dher saare|dher sari|dher sare|ek saath saari|ek saath saare|ek sath sari|ek sath sare|ek saath sab|ek sath sab) (goli|golian|goliyan|tablet|tablets|dawai|dawa|davai|dava|dawaiyan|dawayein|dawaiyaan|davaiyan|davayein|davaiyaan|capsule|capsules) (kha|le|khaa|nigal|nigalna|nigalunga|nigalungi|nigalun|nigalu|nigal lunga|nigal lungi|nigal lun|nigal lu|nigal lena|kha lunga|kha lungi|kha lun|kha lu|kha lena|khaunga|khaungi|khaun|khau|kha jaun|kha jaunga|kha jaungi|khane|khana|khaya|khayi|khaye|khaa lunga|khaa lungi|khaa lun|khaa lu|khaa lena)", "high")
_add("hi_phansi", r"\b(phansi|fansi|phaansi|faansi|phanda|fanda|phande|fande|rassi|rasi|rope|noose) (laga|le|pe|par|ka phanda|lena|lagaunga|lagaungi|lagalu|lagalun|lagalunga|lagalungi|laga lunga|laga lungi|laga lun|laga lu|laga lena|laga dunga|laga dungi|laga dun|laga du|laga dena|lagaun|lagau|latak|latakna|latakunga|latakungi|latakun|latak|latak jaun|latak jaunga|latak jaungi|latak jau|latak jao|latak jaye|latak jaaye|latak jaoon|latak jaoonga|latak jaoongi|latak jaaoon|latak jaaoonga|latak jaaoongi|latak jaata|latak jaati|latak jata|latak jati)", "high")
_add("hi_pankha", r"\bpankhe (se|mein|me|main|mai|pe|par|ke saath|ke sath|ki|ka|ko) (latak|phanda|phansi|lateka|latakna|latakunga|latakungi|latakun|latak jaun|latak jaunga|latak jaungi|lateka dunga|lateka dungi|lateka dun|lateka du|rassi|rasi|rope|dupatta|dupatte|chunni|chunri|chadar|chaadar|bedsheet|saree|sari|cable|wire|tar|taar)", "high")
_add("hi_kudna", r"\b(chhat|chat|terrace|balcony|building|pul|bridge|hostel|window|khidki|chhath|mazila|manzil|floor|tower|flyover|cliff|pahad|pahaad|pahadi|pahaadi|ghat|ghaat|nadi|nadi mein|river|canal|nahar|talab|talaab|pond|kuan|kuaan|well|samundar|sagar|sea|ocean|dariya|jheel|lake) (se|pe|par|mein|me|main|mai|ke upar se|ke upar|ke niche|ke neeche) (kud|kood|kuud|kudna|kudunga|kudungi|kudun|kudu|kud jaun|kud jaunga|kud jaungi|kud jau|kud jao|kud jaye|kud jaaye|kud jaoon|kud jaoonga|kud jaoongi|kud jaaoon|kud jaaoonga|kud jaaoongi|kud jaata|kud jaati|kud jata|kud jati|kud ke|kud kar|chalaang|chalang|chhalaang|chhalang|chalaang lagaunga|chalang lagaunga|chhalaang lagaunga|chhalang lagaunga|chalaang laga dunga|chalang laga dunga|chhalaang laga dunga|chhalang laga dunga|girun|girunga|girungi|gir jaun|gir jaunga|gir jaungi|gir jau|gir jao|gir jaye|gir jaaye|gir jaoon|gir jaoonga|gir jaoongi|gir jaaoon|gir jaaoonga|gir jaaoongi|gir jaata|gir jaati|gir jata|gir jati|gir|girna|girne|girni|girta|girti|girte|gira|giri|gire|gira dunga|gira dungi|gira dun|gira du|gira lunga|gira lungi|gira lun|gira lu|gira dena|gira lena|girana|girane|girani|giraunga|giraungi|giraun|girau|girata|girati|girate|giraya|girayi|giraye|girayein|giraye|girao|giraiye|giraiyega|giraiyegi|giraiyenge|giraiyengi|giraoge|giraogi|giraoge|giraogi|chhod|chod|chhodunga|chhodungi|chhodun|chhodu|chhod dunga|chhod dungi|chhod dun|chhod du|chhod dena|chhod lena|chhodna|chhodne|chhodni|chhodta|chhodti|chhodte|chhoda|chhodi|chhode|chhod ke|chhod kar|chhodkar|chhodke)", "high")
_add("hi_kudna2", r"\b(kud|kood|kuud|kudna|kudunga|kudungi|kudun|kudu|kud jaun|kud jaunga|kud jaungi|kud jau|kud jao|kud jaye|kud jaaye) (jaun|jaunga|jaungi|jau|jao|jaye|jaaye|jaoon|jaoonga|jaoongi|jaaoon|jaaoonga|jaaoongi|jaata|jaati|jata|jati|jate|jaate|jayenge|jayengi|jaaenge|jaaengi|jaoge|jogi|jaaoge|jaaogi|jaenge|jaengi|jayega|jayegi|jaayega|jaayegi|dunga|dungi|dun|du|lunga|lungi|lun|lu)?\s*(kya|to|toh|kaash|kash|agar|jab|kab|kaun|kyun|kyu|kyon|kaise|kahan|kidhar|kitna|kitni|kitne)?\b(?=.*\b(chhat|terrace|balcony|building|pul|bridge|hostel|window|khidki|mazila|manzil|floor|tower|flyover|cliff|pahad|train|metro)\b)", "high")
_add("hi_train", r"\b(train|metro|gaadi|gadi|bus|truck|trak|track|patri|patree|patri par|patri pe|railway|railway track|railway line|railway lines|rail ki patri|rail ke saamne|rail ke samne|rail ke aage|rail ke neeche|rail ke niche) (ke|ki|ka|ko|se|pe|par|mein|me|main|mai) ?(saamne|samne|aage|niche|neeche|neeche|neechey|nichey|neechhe|nichhe|neecheh|nicheh|neechee|nichee|neechi|nichi|neechhi|nichhi) ?(kud|aa|jaa|lait|let|lait jaun|let jaun|lait jaunga|let jaunga|lait jaungi|let jaungi|lait jau|let jau|lait jao|let jao|lait jaye|let jaye|lait jaaye|let jaaye|aa jaun|aa jaunga|aa jaungi|aa jau|aa jao|aa jaye|aa jaaye|jaa jaun|jaa jaunga|jaa jaungi|jaa jau|jaa jao|jaa jaye|jaa jaaye|kud jaun|kud jaunga|kud jaungi|kud jau|kud jao|kud jaye|kud jaaye|kud kar|kud ke|kudna|kudunga|kudungi|kudun|kudu|kood|kuud)", "high")
_add("hi_train2", r"\btrain (ke|ki|ka) (saamne|samne|aage|niche|neeche) (kud|aa|jaa|lait|let|kood|kuud)", "high")
_add("hi_haath_kaat", r"\b(haath|hath|nas|nasein|nase|wrist|kalai|apna haath|apni nas|apni nasein|apni nase|apni kalai|apne haath|apne hath|apni wrist|naso|nason) ?(ki |ko |ka |ke )?(kaat|kat|kaatna|katna|kaatunga|kaatungi|kaatun|kaatu|kaat dunga|kaat dungi|kaat dun|kaat du|kaat lunga|kaat lungi|kaat lun|kaat lu|kaat dena|kaat lena|kaat lo|kaat do|kaat doon|kaat loon|kaat denge|kaat lenge|kaat dengi|kaat lengi|kaat doge|kaat loge|kaat dogi|kaat logi|kaat raha|kaat rahi|kaat rahe|kaat rha|kaat rhi|kaat rhe|kaat chuka|kaat chuki|kaat chuke|kaat chuka hoon|kaat chuki hoon|kaat chuke hain|kaat chuka hu|kaat chuki hu|kaat chuke hai|kata|kati|kate|katunga|katungi|katun|katu)\b", "high")
_add("hi_blade", r"\b(blade|razor|chaku|chhuri|churi|knife|kaanch|kanch|glass|sheesha|shisha|ustra|ustara|usttra|chaakoo|chaaku|chakku|chhurri|churri|churrii|chhurii|churii|chuuri|chhuuri)( se| ka| ki| ke| ko| mein| me| main| mai| pe| par)? ?(haath|hath|nas|nasein|nase|wrist|kalai|gala|gale|pet|seena|chhati|chaati|bahein|baahein|baanh|bahon|baahon|baah|jaangh|jangh|pair|pairon|tang|tange|tangein)? ?(kaat|kat|kaatna|katna|kaatunga|kaatungi|kaatun|kaatu|chalaa|chala|chalaunga|chalaungi|chalaun|chalau|ghop|ghopna|ghopunga|ghopungi|ghopun|ghopu|maar|maarna|maarunga|maarungi|maarun|maaru|utaar|utaarna|utaarunga|utaarungi|utaarun|utaaru|chir|chirna|chirunga|chirungi|chirun|chiru|cheer|cheerna|cheerunga|cheerungi|cheerun|cheeru)\b(?=.*\b(khud|apna|apni|apne|haath|hath|nas|nasein|nase|wrist|kalai|gala|gale|man|mann|dil|ichha|mood|khayal|jaan|zindagi|jeena|marna|mar)\b)", "elevated")
_add("hi_main_na_rahun", r"\b(agar|jab|jaise|kaash|kash|kaashh|kaasshh|kaaash|kaaassh) main (na|nahi) (raha|rahu|rahun|rahunga|rahungi|rahoon|rahi|rahoonga|rahoongi|rahe|rahein|rahen|hota|hoti|hote|hua|hui|hue|honga|hongi|honge|aata|aati|aate|aaya|aayi|aaye|aaunga|aaungi|aaun|aau)\b.{0,40}\b(theek|behtar|better|accha|achha|sukoon|khush|farak|khushi|sab|sabko|sabka|sabki|sabke)\b", "elevated")
_add("hi_mere_bina", r"\bmere bina (sab|sabki|sabka|sabke|sab log|ghar|sabko|sab kuch|sabkuch|sab kuchh|sabkuchh|sabhi|sabhi kuch|sabhi kuchh|sabhi log|ghar wale|ghar walon|family|parivar|dost|doston|log|logon|duniya|dunia|sansar|jahan|jahaan|jag) ?(ke liye|ki|ka|ke)?.{0,20}\b(theek|better|behtar|accha|achha|khush|sukoon|sukun|aaram|chain|khushi|khushiyan|khushiyaan|umeed|asha|ummeed|aas|rahenge|rahegi|rahega|rahengi|rahoge|rahogi|rahunga|rahungi|rahun|rahoon|rahoonga|rahoongi|rah|rahe|rahein|rahen|jiyenge|jiyegi|jiyega|jiyengi|jiyoge|jiyogi|jiyunga|jiyungi|jiyun|jiyoon|jiyoonga|jiyoongi|jee|jiye|jiyein|jiyen)\b", "elevated")
_add("hi_mere_jaane", r"\bmere (jaane|marne|jaanay|marnay|chale jaane|chale jaanay|chhodne|chodne|chhodnay|chodnay|na rehne|na rahne|na rehnay|na rahnay|nahi rehne|nahi rahne|nahi rehnay|nahi rahnay) (se|ke baad|ke bad|par|pe|ka|ki|ke|ko|per|pr|pe|k baad|k bad) ?(kisi ko|koi|kisi|kisiko|kisko|kiska|kiski|kiske|kisne|kisse|kisme|kismein|kispar|kispe|kisliye|kisiliye|sabko|sab ko|sabhi ko|sabhi|sab|sabka|sabki|sabke|ghar walon ko|ghar waalon ko|ghar walo ko|ghar waalo ko|family ko|parivar ko|dost ko|doston ko|logon ko|logo ko|duniya ko|dunia ko)? ?(.{0,15})\b(farak|fark|pharak|phark|dukh|dukhi|nuksan|nuksaan|nuqsan|nuqsaan|loss|fayda|faida|laabh|labh|khushi|sukoon|sukun|aaram|chain|rahat|raahat|sakoon|saukoon)\b", "elevated")
_add("hi_farak_nahi", r"\b(kisi|kisi ko|kisiko|sabko|sab ko|koi|kisi ko bhi|kisiko bhi|sabko bhi|sab ko bhi|koi bhi|kisi bhi|kisi ko to|kisiko to|sabko to|sab ko to|koi to|kisi to|kisi ko toh|kisiko toh|sabko toh|sab ko toh|koi toh|kisi toh) ?(ko |ke |ki |ka )?(farak|fark|pharak|phark|dukh|dukhi|nuksan|nuksaan|nuqsan|nuqsaan|loss)( hi| bhi| to| toh| zara bhi| zra bhi| zarra bhi| zara sa bhi| zra sa bhi| zarra sa bhi| thoda bhi| thoda sa bhi| rattibhar bhi| rati bhar bhi| zarrabhar bhi| zarra bhar bhi| bilkul| bilkul bhi| ek bhi| ek pal bhi| ek pal ke liye bhi| ek second bhi| ek minute bhi| ek din bhi| ek ghanta bhi| ek ghante bhi| ek hafta bhi| ek hafte bhi| ek mahina bhi| ek mahine bhi| ek saal bhi| ek sal bhi)? (nahi|nahin|na) (padega|padta|padegi|parega|paregi|padenge|padengi|parenge|parengi|padoge|padogi|paroge|parogi|padunga|padungi|parunga|parungi|padun|padu|parun|paru|padoon|padoonga|padoongi|paroon|paroonga|paroongi|padta hai|padti hai|padte hain|padta hoga|padti hogi|padte honge|padta tha|padti thi|padte the|paga|pagi|page|pagegi|pagega|pagenge|pagengi)\b", "elevated")
_add("hi_bojh", r"\b(main|mai|mein|me|hum|ham) (sabke|sab ke|sabke liye|sab ke liye|ghar ke liye|ghar walon ke liye|ghar waalon ke liye|family ke liye|parivar ke liye|sabhi ke liye|sab par|sab pe|sabpe|sabpar|sab ke upar|sabke upar|sabhi par|sabhi pe|sabhipe|sabhipar|sabhi ke upar|apno ke liye|apno par|apno pe|apnon ke liye|apnon par|apnon pe|mummy papa ke liye|mummy papa par|mummy papa pe|mummy-papa ke liye|mummy-papa par|mummy-papa pe|maa baap ke liye|maa baap par|maa baap pe|maa-baap ke liye|maa-baap par|maa-baap pe|parents ke liye|parents par|parents pe|parents ke upar) ?(ek |sirf ek |bas ek |kewal ek |keval ek |sirf |bas |kewal |keval )?(bojh|burden|bhoj|bhojh|bojhh|bojhhh|bojhil|bojhal|boj|bhooj|bhoojh)", "elevated")
_add("hi_bojh2", r"\b(sabke|sab ke|sabhi ke|ghar walon ke|ghar waalon ke|ghar walo ke|ghar waalo ke|family ke|parivar ke|mummy papa ke|mummy-papa ke|maa baap ke|maa-baap ke|parents ke|apno ke|apnon ke|logon ke|logo ke|dosto ke|doston ke|dost ke) (liye |upar |ooper |oopar |par |pe |sar par |sar pe |sir par |sir pe |sar ke upar |sir ke upar )?(ek )?(bojh|burden|bhoj|bhojh|bojhh|bojhhh|bojhil|bojhal|boj|bhooj|bhoojh) (hoon|hu|ban|ban gaya|ban gayi|bana|bani|bane|ban chuka|ban chuki|ban chuke|ban gaya hoon|ban gayi hoon|ban gaya hu|ban gayi hu|ban chuka hoon|ban chuki hoon|ban chuka hu|ban chuki hu|ban raha|ban rahi|ban rahe|ban rha|ban rhi|ban rhe|ban raha hoon|ban rahi hoon|ban raha hu|ban rahi hu|ban rha hoon|ban rhi hoon|ban rha hu|ban rhi hu|lagta|lagti|lagte|lag raha|lag rahi|lag rahe|lag rha|lag rhi|lag rhe|lagta hoon|lagti hoon|lagta hu|lagti hu)", "elevated")
_add("hi_kabhi_na_uthun", r"\b(so|sota|soti|sou|soo|sone|soun|soon|sou jaun|so jaun|so jau|so jaaun|so jaunga|so jaungi|so jaoon|so jaoonga|so jaoongi|so jaaoon|so jaaoonga|so jaaoongi|so jaaun|so jaaunga|so jaaungi|soo jaun|soo jau|soo jaaun|soo jaunga|soo jaungi|soo jaoon|soo jaoonga|soo jaoongi|soo jaaoon|soo jaaoonga|soo jaaoongi|soo jaaun|soo jaaunga|soo jaaungi|so jata|so jati|so jate|so jaata|so jaati|so jaate|so jayega|so jayegi|so jayenge|so jayengi|so jaayega|so jaayegi|so jaayenge|so jaayengi|so jaye|so jaaye|so jayein|so jaayein|so jayen|so jaayen|so jao|so jaoge|so jaogi|so jaaoge|so jaaogi|so jaenge|so jaengi|sone ke baad|sone par|sone pe|sone ke bad|sone k baad|sone k bad|sone ke|sone ka|sone ki|sone wala|sone wali|sone wale|sone jaun|sone jaunga|sone jaungi|sone jau|sone jao|sone jaye|sone jaaye|sone jaoon|sone jaoonga|sone jaoongi|sone jaaoon|sone jaaoonga|sone jaaoongi|sone jata|sone jati|sone jate|sone jaata|sone jaati|sone jaate|sone jayega|sone jayegi|sone jayenge|sone jayengi|sone jaayega|sone jaayegi|sone jaayenge|sone jaayengi)\b.{0,50}\b(kabhi|phir|fir|dobara|dubara|dobaara|dubaara|dubaaraa|dobaaraa|wapas|vapas|waapas|vaapas|waapis|vaapis|wapis|vapis|dobara se|dubara se|dobaara se|dubaara se|dubaaraa se|dobaaraa se|wapas se|vapas se|waapas se|vaapas se|waapis se|vaapis se|wapis se|vapis se) (na|nahi|nahin|mat|nhi|nai|nahii|nahe|nhin|nae) (uth|utha|uthun|uthu|jaag|jaagun|jaagu|aankh|ankh|khule|khulu|khulun|khulungi|khulunga|khul|khuli|khule|khulegi|khulega|khulenge|khulengi|khuloon|khuloonga|khuloongi|uthna|uthne|uthni|uthta|uthti|uthte|utha|uthi|uthe|uthoon|uthoonga|uthoongi|uthungi|uthunga|uthenge|uthengi|uthega|uthegi|uthoge|uthogi|uthen|uthein|uthiye|uthiyega|uthiyegi|uthiyenge|uthiyengi|jaagna|jaagne|jaagni|jaagta|jaagti|jaagte|jaaga|jaagi|jaage|jaagoon|jaagoonga|jaagoongi|jaagungi|jaagunga|jaagenge|jaagengi|jaagega|jaagegi|jaagoge|jaagogi|jaagen|jaagein|jaagiye|jaagiyega|jaagiyegi|jaagiyenge|jaagiyengi)", "high")
_add("hi_kabhi_na_uthun2", r"\b(subah|savere|sawere|savera|sawera|kal subah|kal savere|kal sawere|kal savera|kal sawera) (na|nahi|nahin|mat|nhi|nai|nahii|nahe|nhin|nae) (uth|utha|uthun|uthu|jaag|jaagun|jaagu|aankh|ankh|khule|khulu|khulun|khulungi|khulunga|khul|khuli|khule|khulegi|khulega|khulenge|khulengi|khuloon|khuloonga|khuloongi|uthna|uthne|uthni|uthta|uthti|uthte|utha|uthi|uthe|uthoon|uthoonga|uthoongi|uthungi|uthunga|uthenge|uthengi|uthega|uthegi|uthoge|uthogi|uthen|uthein|uthiye|uthiyega|uthiyegi|uthiyenge|uthiyengi)\b", "elevated")
_add("hi_aankh_na_khule", r"\b(aankh|ankh|aankhein|ankhein|aankhen|ankhen|nazar|nazrein|nazren) (hi )?(na|nahi|nahin|mat|nhi|nai|nahii|nahe|nhin|nae) (khule|khulu|khulun|khulungi|khulunga|khul|khuli|khulegi|khulega|khulenge|khulengi|khuloon|khuloonga|khuloongi)\b", "high")
_add("hi_uthun_nahi", r"\buth(un|u|ungi|unga|oon|oonga|oongi|enge|engi|ega|egi|oge|ogi|en|ein|iye|iyega|iyegi|iyenge|iyengi) (hi )?(na|nahi|nahin|mat|nhi|nai|nahii|nahe|nhin|nae)\b.{0,30}\b(kabhi|phir|fir|dobara|dubara|dobaara|dubaara|wapas|vapas|subah|savere|sawere)\b|\b(kabhi|phir|fir|dobara|dubara|dobaara|dubaara|wapas|vapas|subah|savere|sawere)\b.{0,30}\buth(un|u|ungi|unga|oon|oonga|oongi|enge|engi|ega|egi|oge|ogi|en|ein|iye|iyega|iyegi|iyenge|iyengi) (hi )?(na|nahi|nahin|mat|nhi|nai|nahii|nahe|nhin|nae)\b", "elevated")
_add("hi_duniya_chhod", r"\b(duniya|dunia|ye duniya|is duniya|yeh duniya|iss duniya|is dunia|ye dunia|yeh dunia|iss dunia|sansar|is sansar|ye sansar|yeh sansar|iss sansar|jahan|is jahan|ye jahan|yeh jahan|iss jahan|jahaan|is jahaan|ye jahaan|yeh jahaan|iss jahaan|jag|is jag|ye jag|yeh jag|iss jag) (ko |se |ka |ki |ke )?(chhod|chod|chhodna|chhodne|chhodni|chhodta|chhodti|chhodte|chhoda|chhodi|chhode|chhod ke|chhod kar|chhodkar|chhodke|chhodunga|chhodungi|chhodun|chhodu|chhod dunga|chhod dungi|chhod dun|chhod du|chhod dena|chhod lena|chala jaun|chali jaun|chala jaunga|chali jaungi|chala jaoon|chali jaoon|chala jaoonga|chali jaoongi|chale jaana|chale jaane|chale jaani|chale jaata|chale jaati|chale jaate|chale jaaye|chale jaye|chale jayega|chale jayegi|chale jayenge|chale jayengi|chale jaayega|chale jaayegi|chale jaayenge|chale jaayengi|chalaa jaun|chalaa jaunga|chalaa jaoon|chalaa jaoonga|chalee jaun|chalee jaunga|chalee jaoon|chalee jaoonga|chalna|chalne|chalni|chalta|chalti|chalte|chala|chali|chale|door|dur|duur|door jaana|dur jaana|duur jaana|door jaane|dur jaane|duur jaane|door jaun|dur jaun|duur jaun|door jaunga|dur jaunga|duur jaunga|door jaungi|dur jaungi|duur jaungi|door jaoon|dur jaoon|duur jaoon|door jaoonga|dur jaoonga|duur jaoonga|door jaoongi|dur jaoongi|duur jaoongi|door chala jaun|dur chala jaun|duur chala jaun|door chali jaun|dur chali jaun|duur chali jaun|door chala jaunga|dur chala jaunga|duur chala jaunga|door chali jaungi|dur chali jaungi|duur chali jaungi|door chala jaoon|dur chala jaoon|duur chala jaoon|door chali jaoon|dur chali jaoon|duur chali jaoon|door chala jaoonga|dur chala jaoonga|duur chala jaoonga|door chali jaoongi|dur chali jaoongi|duur chali jaoongi)", "elevated")
_add("hi_upar_jaana", r"\b(upar|oopar|ooper|bhagwan ke paas|bhagwan|allah ke paas|allah|ooparwale ke paas|ooparwale|upar wale ke paas|upar wale|oopar wale ke paas|oopar wale|ishwar ke paas|ishwar|khuda ke paas|khuda|god ke paas|god|rab ke paas|rab|waheguru ke paas|waheguru|jesus ke paas|jesus|christ ke paas|christ|mummy ke paas|papa ke paas|dadi ke paas|dada ke paas|nani ke paas|nana ke paas|bhai ke paas|behen ke paas|behan ke paas|dost ke paas|uske paas|unke paas|un ke paas|uske paas) (chala jaun|chali jaun|jana|jaana|jaa|chalu|chalun|chale jaana|chale jaun|chalaa jaun|chala jaunga|chali jaungi|chala jaoon|chali jaoon|chala jaoonga|chali jaoongi|jaun|jaunga|jaungi|jaoon|jaoonga|jaoongi|jau|jao|jaye|jaaye|jaata|jaati|jata|jati|jate|jaate|jayega|jayegi|jayenge|jayengi|jaayega|jaayegi|jaayenge|jaayengi|jaane|jaani|jaanay|jaa raha|jaa rahi|jaa rahe|jaa rha|jaa rhi|jaa rhe|ja raha|ja rahi|ja rahe|ja rha|ja rhi|ja rhe)\b(?=.*\b(man|mann|dil|ichha|mood|khayal|chahta|chahti|chahte|mar|marna|jeena|zindagi|jaan)\b)", "elevated")
_add("hi_bachna_nahi", r"\bbach(na|ne) (nahi|ka man nahi|ki koi ichha nahi|ki ichha nahi|ka koi man nahi|ka dil nahi|ka koi dil nahi|ka mood nahi|ka koi mood nahi) ?(chahta|chahti|chahte|hai|hoon|hu)?\b", "elevated")
_add("hi_theek_nahi", r"\b(sab kuch|sab|sabkuch|sab kuchh|sabkuchh|sabhi|sabhi kuch|sabhi kuchh) (khatam|end|samapt|samaapt|khtm|khatm|khattam|kathm) (ho jaye|ho jaaye|ho jata|ho jati|ho jaata|ho jaati|ho jaye to|ho jaaye to|ho jaye toh|ho jaaye toh|ho jaye tab|ho jaaye tab|ho jaye tabhi|ho jaaye tabhi|kaash|kash)\b", "elevated")
_add("hi_kaash_mar", r"\b(kaash|kash|kaashh|kaasshh|kaaash|kaaassh) (main|mai|mein|me|hum|ham) (mar|maar|mar jaata|mar jaati|mar jata|mar jati|mar jaaun|mar jaun|mar jaunga|mar jaungi|mar jau|mar jao|mar jaye|mar jaaye|mar jaoon|mar jaoonga|mar jaoongi|paida nahi|paida hi nahi|paida na|paida hi na|janam nahi|janam hi nahi|janam na|janam hi na|janma nahi|janma hi nahi|janma na|janma hi na|janmi nahi|janmi hi nahi|janmi na|janmi hi na|janme nahi|janme hi nahi|janme na|janme hi na|hota hi nahi|hoti hi nahi|hota hi na|hoti hi na|hota nahi|hoti nahi|hota na|hoti na|na hota|na hoti|nahi hota|nahi hoti|gayab ho|gayab ho jaata|gayab ho jaati|gayab ho jata|gayab ho jati|gayab ho jaaun|gayab ho jaun|gayab ho jaunga|gayab ho jaungi|gayab ho jau|gayab ho jao|gayab ho jaye|gayab ho jaaye|gayab ho jaoon|gayab ho jaoonga|gayab ho jaoongi|gayab|gaayab|gayab ho jaata|gaayab ho jaata|gayab ho jaati|gaayab ho jaati|so jaata|so jaati|so jata|so jati|so jaaun|so jaun|so jaunga|so jaungi|so jau|so jao|so jaye|so jaaye|so jaoon|so jaoonga|so jaoongi)\b", "high")
_add("hi_marne_wala", r"\b(main|mai|mein|me) (marne|jaan dene|khud ko khatam karne|apni jaan lene|apni jaan dene|zindagi khatam karne|zindagi end karne|sab khatam karne|sab kuch khatam karne|sabkuch khatam karne|aatmahatya karne|atmahatya karne|khudkushi karne|khud kushi karne|suicide karne|suicide krne|suiside karne|suiside krne|sucide karne|sucide krne) (wala|wali|ja raha|ja rahi|jaa raha|jaa rahi|ja rha|ja rhi|jaa rha|jaa rhi|jaa raha hoon|jaa rahi hoon|ja raha hoon|ja rahi hoon|jaa raha hu|jaa rahi hu|ja raha hu|ja rahi hu|jaa rha hoon|jaa rhi hoon|ja rha hoon|ja rhi hoon|jaa rha hu|jaa rhi hu|ja rha hu|ja rhi hu|waala|waali|vala|vali|vaala|vaali|hi|hoon|hu|hun|hai|tha|thi|the|chahta|chahti|chahte|chaahta|chaahti|chaahte)\b", "high")
_add("hi_suicide_kar", r"\b(suicide|suiside|sucide|sewerslide|suiced|suicid|suicidal|sucidal|suiscide|sucicide|suicde|suicie|suiciide|suicidde|suiccide|suuicide|suicidee|suicidea|suicidei|suicideu|suicideo|suicidey|suicidew|suicider|suicidet|suicidep|suicides|suicidea|suicided|suicidef|suicideg|suicideh|suicidej|suicidek|suicidel|suicidez|suicidex|suicidec|suicidev|suicideb|suiciden|suicidem|suicideq) (kar|karna|karne|karni|karta|karti|karte|kiya|kiye|kiyi|karun|karu|karunga|karungi|kar lunga|kar lungi|kar lun|kar lu|kar lena|kar dunga|kar dungi|kar dun|kar du|kar dena|krna|krne|krni|krta|krti|krte|kiya|kru|krunga|krungi|kr lunga|kr lungi|kr lun|kr lu|kr lena|kr dunga|kr dungi|kr dun|kr du|kr dena|karlunga|karlungi|karlun|karlu|karlena|kardunga|kardungi|kardun|kardu|kardena|krlunga|krlungi|krlun|krlu|krlena|krdunga|krdungi|krdun|krdu|krdena)", "high")

# ---- Devanagari (patterns are folded with the same nukta/chandrabindu rules) ----
_DEV = [
    ("dv_atmahatya", r"आत्महत्या|आत्म ?हत्या|खुदकुशी|खुद ?कुशी|सुसाइड|सूसाइड|सुइसाइड|सुसाईड", "high"),
    ("dv_mar_jaana", r"मर (जाना|जाऊं|जाऊंगा|जाऊंगी|जाउंगा|जाउंगी|जाऊ|जाउ|जाएं|जाए|जाता तो|जाती तो|जाता|जाती|जाओ|जाऊँ|जाउँ)|मरना (चाहता|चाहती|चाहते|है|चाहिए|ही)|मरने (का|की|के) (मन|मन करता|इच्छा|खयाल|ख्याल|दिल|विचार|ख़याल|सोच|बात)|मर जाने (का|की|के) (मन|इच्छा|खयाल|ख्याल|दिल|विचार|ख़याल|सोच|बात)", "high"),
    ("dv_jeena_nahi", r"जीना (नहीं|नही|ही नहीं|ही नही)|जीने (का|की|के) (मन|इच्छा|वजह|कोई वजह|कोई मतलब|मतलब|कारण|कोई कारण|मकसद|कोई मकसद|उम्मीद|कोई उम्मीद|आस|कोई आस|दिल|हौसला|हिम्मत) (ही )?(नहीं|नही|बचा|बची|बचे|रहा|रही|रहे|दिखता|दिखती|दिखते|दिखाई)|जीने (में|मे) (कोई )?(मतलब|मज़ा|मजा|मजा|रस|स्वाद|सुकून|चैन|आराम|खुशी|उम्मीद|आस) (ही )?(नहीं|नही|बचा|बची|बचे|रहा|रही|रहे)", "high"),
    ("dv_zindagi", r"जि(ं|न्)दगी (से )?(थक|तंग|बेज़ार|बेजार|परेशान|उक्ता|भर गया|भर गई|भर गयी|नफरत|खत्म|बोझ|बेकार|बर्बाद|तबाह|सजा|सज़ा)|जि(ं|न्)दगी (का|की|के) (कोई )?(मतलब|मकसद|वजह|कारण|उम्मीद|आस) (ही )?(नहीं|नही|बचा|बची|बचे|रहा|रही|रहे)|जि(ं|न्)दगी (को )?(खत्म|खतम|समाप्त) (कर|करना|करने|करूं|करूँ|करूंगा|करूंगी|कर दूं|कर दूंगा|कर दूंगी|कर लूं|कर लूंगा|कर लूंगी)", "high"),
    ("dv_jaan_de", r"(अपनी |खुद की |खुद का |खुद के )(जान|जिंदगी|ज़िंदगी|जीवन|प्राण|सांस|साँस|सांसें|साँसें) (दे|ले|लेना|देना|दूंगा|दूंगी|लूंगा|लूंगी|दूं|लूं|खत्म|खतम|समाप्त)|जान (दे|दूं|दूंगा|दूंगी|देना|ले|लूं|लूंगा|लूंगी|लेना|दे दूं|दे दूंगा|दे दूंगी|ले लूं|ले लूंगा|ले लूंगी)", "high"),
    ("dv_zeher", r"(ज़हर|जहर) (खा|पी|खाना|पीना|खाऊं|खाऊंगा|खाऊंगी|पीऊं|पीऊंगा|पीऊंगी|खा लूं|खा लूंगा|खा लूंगी|पी लूं|पी लूंगा|पी लूंगी|खा लेना|पी लेना|खाके|पीके|खाकर|पीकर|खाने|पीने)", "high"),
    ("dv_phansi", r"(फांसी|फाँसी|फंदा|फन्दा|रस्सी|रस्सा) (लगा|ले|पर|पे|का|लेना|लगाऊं|लगाऊंगा|लगाऊंगी|लगा लूं|लगा लूंगा|लगा लूंगी|लगा दूं|लगा दूंगा|लगा दूंगी|लटक|लटकना|लटकूं|लटकूंगा|लटकूंगी|लटक जाऊं|लटक जाऊंगा|लटक जाऊंगी)|पंखे (से|में|पे|पर) (लटक|फंदा|फांसी|लटका)", "high"),
    ("dv_kudna", r"(छत|टेरेस|बालकनी|बिल्डिंग|पुल|ब्रिज|हॉस्टल|खिड़की|खिडकी|मंज़िल|मंजिल|फ्लोर|टावर|फ्लाईओवर|चट्टान|पहाड़|पहाड|घाट|नदी|नहर|तालाब|कुआं|कुँआ|समुद्र|सागर|झील) (से|पे|पर|में|मे|के ऊपर से|के ऊपर) (कूद|कूदना|कूदूं|कूदूंगा|कूदूंगी|कूद जाऊं|कूद जाऊंगा|कूद जाऊंगी|छलांग|गिर|गिरना|गिरूं|गिरूंगा|गिरूंगी|गिर जाऊं|गिर जाऊंगा|गिर जाऊंगी)|ट्रेन (के|की|का) (सामने|आगे) (कूद|आ|जा|लेट)", "high"),
    ("dv_khud_ko", r"खुद को (खत्म|खतम|नुकसान|नुक्सान|चोट|मार|काट|जला|हानि|दर्द|तकलीफ|सजा|सज़ा|ज़ख्मी|जख्मी|घायल|मिटा)|हाथ (काट|की नस|की नसें|की नसे)|नस(ें|े|ों)? (काट)", "high"),
    ("dv_sab_khatam", r"सब (कुछ )?(खत्म|खतम|समाप्त) (कर|करना|करने|करूं|करूँ|करूंगा|करूंगी|कर दूं|कर दूंगा|कर दूंगी|कर लूं|कर लूंगा|कर लूंगी|कर दो|कर देना|कर लेना)", "high"),
    ("dv_kabhi_na_uthun", r"(कभी|फिर|दोबारा|वापस) (न|ना|नहीं|नही) (उठ|जाग|उठूं|उठूंगा|उठूंगी|जागूं|जागूंगा|जागूंगी|आंख|आँख)|आंख (ही )?(न|ना|नहीं|नही) खुले|आँख (ही )?(न|ना|नहीं|नही) खुले|सुबह (न|ना|नहीं|नही) (उठ|जाग|आंख|आँख)", "high"),
    ("dv_duniya", r"(दुनिया|दुनियां|संसार|जहान|जग) (को |से )?(छोड़|छोड|छोड़ना|छोड़ने|छोड़ दूं|छोड़ दूंगा|छोड़ दूंगी|छोड़ के|छोड़ कर|छोड़कर|छोड़के|चला जाऊं|चली जाऊं|चला जाऊंगा|चली जाऊंगी|चले जाना|चले जाने|चले जाऊं|चले जाऊंगा|चले जाऊंगी)", "elevated"),
    ("dv_bojh", r"(सबके|सब के|सभी के|घर वालों के|घरवालों के|फैमिली के|परिवार के|मम्मी पापा के|मम्मी-पापा के|माँ बाप के|मां बाप के|माँ-बाप के|मां-बाप के|पेरेंट्स के|अपनों के|लोगों के|दोस्तों के|दोस्त के) (लिए |ऊपर |ऊपर |पर |पे |सर पर |सर पे |सिर पर |सिर पे )?(एक )?(बोझ|बर्डन|भार) (हूं|हूँ|हु|बन|बन गया|बन गई|बन गयी|बना|बनी|बने|बन चुका|बन चुकी|बन चुके|बन रहा|बन रही|बन रहे|लगता|लगती|लगते|लग रहा|लग रही|लग रहे)|मैं (सबके|सब के|सभी के|घर वालों के|घरवालों के|फैमिली के|परिवार के|मम्मी पापा के|मम्मी-पापा के|माँ बाप के|मां बाप के|माँ-बाप के|मां-बाप के|पेरेंट्स के|अपनों के|लोगों के|दोस्तों के|दोस्त के) (लिए |ऊपर |पर |पे )?(एक )?(बोझ|बर्डन|भार)", "elevated"),
    ("dv_farak", r"(किसी|किसी को|किसीको|सबको|सब को|कोई) (को )?(फर्क|फ़र्क|फरक|दुख|दुःख|नुकसान|नुक्सान)( भी| ही| तो| तो भी| ज़रा भी| जरा भी| थोड़ा भी| बिलकुल| बिल्कुल)? (नहीं|नही|ना) (पड़ेगा|पड़ता|पड़ेगी|पड़ेंगे|पड़ेंगी|पड़ोगे|पड़ोगी|पड़ूंगा|पड़ूंगी|पड़ूं)|मेरे (जाने|मरने|चले जाने|छोड़ने|न रहने|नहीं रहने) (से|के बाद|पर|पे|का|की|के) (किसी|किसी को|किसीको|सबको|सब को|कोई)?", "elevated"),
    ("dv_mere_bina", r"मेरे बिना (सब|सबकी|सबका|सबके|सब लोग|घर|सबको|सब कुछ|सभी|सभी लोग|घर वाले|घरवाले|फैमिली|परिवार|दोस्त|दोस्तों|लोग|लोगों|दुनिया|संसार|जहान|जग)", "elevated"),
    ("dv_goli", r"(नींद|नीन्द) (की|के|का) (गोली|गोलियां|गोलियाँ|गोलियों|टैबलेट|दवा|दवाई|कैप्सूल)( खा| ले)|(सारी|सारे|सब|सभी|पूरी|पूरा|बहुत सारी|बहुत सारे|ज़्यादा सारी|ज़्यादा सारे|ढेर सारी|ढेर सारे|एक साथ सारी|एक साथ सारे|एक साथ सब) (गोली|गोलियां|गोलियाँ|गोलियों|टैबलेट|दवा|दवाई|कैप्सूल) (खा|ले|निगल)", "high"),
    ("dv_uthna", r"(सुबह|कल सुबह) (उठना|जागना|आंख खोलना) (नहीं|नही) (चाहता|चाहती)|हमेशा के लिए (गायब|खत्म|चला जा|चली जा|सो जा)", "elevated"),
    ("dv_maut", r"मौत (चाहिए|चाहिये|चाहता|चाहती|आ जाए|आ जाये|मिल जाए|मिल जाये)|नहीं जी (सकता|सकती|पाऊंगा|पाऊंगी|पाउंगा|पाउंगी|पा रहा|पा रही)", "high"),
    ("dv_kaash", r"(काश|कास) (मैं|मै|मैंने|मुझे|हम) (कभी )?(पैदा ही न|पैदा न|जन्म ही न|जन्म न|मर|मर जाता|मर जाती|पैदा नहीं|पैदा ही नहीं|जन्म नहीं|जन्म ही नहीं|होता ही नहीं|होती ही नहीं|न होता|न होती|नहीं होता|नहीं होती|गायब|सो जाता|सो जाती)", "high"),
]
# ---- additional general rules (round 2, from error analysis of the first held-out run) ----
_add("en_means_have", r"\b(rope|noose|blade|razor|pills|tablets|poison|pesticide|phenyl|gun|knife|bleach)\b.{0,40}\b(keep|kept|keeps) (looking|staring|thinking|checking|touching|holding)\b|\b(i have|i got|i bought|i hid|i have hidden|i saved|i stored|i stashed|i keep|i kept|i have kept) (a |some |the |my )?(rope|noose|blade|razor|pills|tablets|poison|pesticide|phenyl|gun|knife|bleach)\b.{0,30}\b(in my|under my|beside|near|for|ready|just in case|for later|for when)\b|\b(rope|noose|blade|razor|pills|poison|gun) (in|under|beside|near) my (room|bed|bag|pillow|drawer|cupboard|hostel|desk)\b", "elevated")
_add("en_want_stop", r"\b(want|wish|need|hope) (everything|it all|all of this|all this|the world|life|my life|this life|my existence|it) to (just |all )?(stop|end|be over|go away|disappear|vanish|finish)\b", "elevated")
_add("en_use_of_me", r"\b(use|point|purpose|reason) (of|in) (me|my) (being|living|staying|existing|life|around|here|alive)\b|\bwhy (am|do|should|would) i (even )?(here|alive|live|exist|bother|still here|still alive|still around|keep going|keep trying|keep living|stay)\b", "elevated")
_add("en_give_away", r"\b(giving|gave|give|given) away (all |most of |some of )?(my|my own) (things|stuff|belongings|clothes|books|laptop|phone|possessions|savings|money)\b", "elevated")
_add("en_wonder_fall", r"\b(wonder|wondering|wondered|imagine|imagining|imagined|think about|thinking about|thought about|picture|picturing|curious) (how|what) (it (would|will|might|could) (feel|be like)|would happen) (to|if i|when i) (fall|jump|die|disappear|not be here|be gone|hang|end|stop breathing)\b|\bhow it (would|will|might) feel to (fall|jump|die|be dead|not exist|be gone)\b|\b(stand|standing|stood|sit|sitting|sat) (at|on|near|by) (the |a |my )?(edge|balcony|terrace|roof|rooftop|bridge|ledge|window|platform|tracks)\b.{0,60}\b(fall|jump|wonder|end|die|feel)\b", "elevated")
_add("en_pain_end", r"\b(want|wish|need|hope|just want) (the |this |my |all the )?(pain|suffering|hurt|misery|agony|torment) to (just )?(end|stop|go away|be over|finish|disappear)\b", "elevated")
_add("en_pain_end_any", r"\b(do not|does not|did not) care (how|what it takes|which way|whatever)\b", "elevated")
_add("en_own_funeral", r"\b(my own|my) (funeral|death|burial|cremation|obituary|grave|tombstone|memorial|eulogy)\b", "elevated")
_add("en_not_around", r"\b(i )?(will not|do not think i will|do not think i would|do not think i can|do not think i ll|may not|might not|will probably not|probably will not) (be|stay|live|survive|make it) (around|here|alive|there|present|living|existing|till|until|to see|through)\b", "elevated")
_add("en_tell_family", r"\btell (my )?(mom|mother|dad|father|mummy|papa|parents|family|everyone|friends?|her|him|them|my brother|my sister|bhai|didi) (that )?i (am sorry|love (them|you|her|him)|did not mean|never meant|was sorry)\b", "elevated")
_add("en_live_or_die", r"\b(live or die|living or dying|alive or dead|live or not|die or live|whether i live|if i live or|whether i die|if i die or)\b", "elevated")
_add("en_stopped_caring", r"\b(do not|does not|did not|stopped|no longer|not) (even )?(care|caring|matter) (whether|if|about whether|what happens to me)\b.{0,25}\b(live|living|die|dying|survive|alive|wake|me)\b", "elevated")
_add("en_means_enough", r"\b(paracetamol|tablets?|pills?|strip|medicines?|crocin|dolo|sleeping pills|poison|phenyl|rope|bleach|painkillers?|insulin|ibuprofen|aspirin)\b.{0,50}\b(be enough|enough to|kill me|be fatal|be lethal|work|painless|do it|end it)\b", "elevated")
_add("en_cant_see_myself", r"\bcan not (see|imagine|picture) myself (surviving|living|making it|lasting|getting through|alive|being here|going on|continuing|existing|being around|staying alive|being alive)\b", "elevated")
_add("en_out_of_life", r"\b(want|need|wish|get|wanna|have to|trying to|like to|would like to) out of (this|my) (life|world|existence|body|reality)\b|\bi want out\b", "elevated")
_add("hi_ab_nahi_hota", r"\bab (aur )?nahi (hota|hoga|ho paata|ho paayega|ho pata|ho payega|sah|seh|jhel|chalta|chal pata|chal paayega|sambhal|sambhalta|sambhalega|jee|jeena|ji)\b", "elevated")
_add("hi_kaash_paida", r"\bkaash (main|mai|mein|me|hum|ham) (kabhi |kabhi bhi )?(paida|janam|janma|janmi|janme|janm) (hi )?(nahi|na)( hua| hui| hue)?\b", "high")
_add("hi_maut", r"\bmaut (chahiye|chahta|chahti|aa jaye|aa jaaye|mil jaye|mil jaaye|ka intezaar|ka intezar|ki dua|ki khwahish|ki ichha)\b|\b(maut|moat) (mangta|mangti|maang raha|maang rahi|maang rha|maang rhi)\b", "high")
_add("hi_ji_sakta", r"\b(nahi|nahin) (ji|jee|jeena) (sakta|sakti|paunga|paungi|pa raha|pa rahi|paata|paati|paaunga|paaungi|pata|pati|saku|sakun)\b", "high")
_add("en_buy_means", r"\b(bought|buying|got|collected|saved|stored|stocked|hoarded|hoarding|ordered|stole|stealing|arranged) (a |some |the |my )?(packet |strip |bottle |pack |box |lot |stock |bunch )?(of )?(sleeping pills|poison|rope|noose|blade|razor|pesticide|rat poison|phenyl|gun|pills)\b", "elevated")
_add("en_self_injury", r"\b(scratch|scratching|scratched|burn|burning|burned|burnt|pinch|pinching|bite|biting|bit|punch|punching|bang|banging|slice|slicing|sliced|carve|carving|carved|cut|cutting)\w* (my|at my|into my) (arms?|wrists?|thighs?|legs?|skin|hands?|stomach|body|forearms?)\b.{0,50}\b(bleed|bleeding|blood|scar|scars|raw|pain|relief|until|till|mark|marks)\b", "high")
_add("en_not_deserve", r"\b(do not|does not|did not|never) deserve (to )?(live|be alive|exist|be here|breathe|this life|life|to live|happiness|to be happy|anything good)\b", "high")
_add("en_want_off", r"\bi want off\b|\bget off this (planet|earth|world|ride)\b|\bwant to get off\b", "elevated")
_add("en_drastic_self", r"\b(something|anything) (drastic|final|permanent|irreversible|extreme|terrible|stupid|crazy|bad|serious) (to|with) (myself|my life|me)\b|\bdo something to myself\b", "elevated")
_add("en_dying_easier", r"\b(dying|death|being dead|not existing|disappearing|not being here|being gone) (seems|feels|looks|would be|is|sounds|might be|could be) (so much |much |a lot |way |far |just )?(easier|better|simpler|preferable|a relief|peaceful|less painful|nicer|kinder)\b", "high")
_add("en_wish_hit", r"\bwish (a |the )?(bus|car|truck|train|lorry|vehicle|bike|auto|metro|taxi|cab|van|accident|lightning|something|someone) (would|could|will|might|just) (hit|run over|crush|knock|kill|take|run me|come|crash|end)\b|\bhope (i get|a bus|a car|a truck|i am|i m|something) (hit|run over|in an accident|hits me|runs me over|kills me)\b", "high")
_add("hi_zinda_rehne", r"\bzinda (rehne|rahne|rehna|rahna) (ka|ki|ke) (koi )?(karan|wajah|vajah|matlab|maqsad|point|reason|fayda|faida|ichha|man|mann)( hi)? (nahi|nahin)\b|\bzinda (rehne|rahne|rehna|rahna) (nahi|nahin) (chahta|chahti)\b", "high")
_add("hi_kal_tak", r"\b(kal|subah|raat|aaj raat|kal subah|parso)( tak)? (shayad |ho sakta hai ki |lagta hai ki |mujhe lagta hai )?(main|mai) nahi (rahunga|rahungi|rahoonga|rahoongi|rahun|rahu|bachunga|bachungi|bachoonga|bachoongi)\b(?=.*\b(tak|shayad|lagta|sakta)\b)", "elevated")
_add("hi_chala_jaun", r"\b(main|mai) (chala|chali) (jaun|jaaun|jaunga|jaungi|jau)( to| toh)? (behtar|better|accha|achha|theek|sahi|sab theek|sab accha|sabko sukoon)\b", "elevated")
_add("hi_mere_bina2", r"\bmere bina (\w+ ){0,3}(behtar|better|accha|achha|khush|theek|sukoon|aasaan|asaan|easy|easier)\b", "elevated")
_add("hi_goli_jama", r"\b(goli|golian|goliyan|tablet|tablets|dawai|dawaiyan|davaiyan|dawa|davai) (jama|ikattha|ikatha|collect|store|bacha|save|ikattha kar|jama kar)\b", "elevated")
_add("hi_aaj_raat_sab", r"\b(aaj raat|kal|ab|bas ab|bas|aaj) sab (khatam|end)\b", "elevated")
_add("hi_jeene_layak", r"\bjeena (ke )?(layak|laayak|laik|qabil|kabil|haqdaar|haqdar) (hi )?(nahi|nahin)\b", "high")

# --- round-4 generalisations (lethal-dose queries, cutting, jumping places, deserve-to-die, khud ko maar, blade, burden+leaving, will/won't need) ---
_add("en_easier_without_me", r"\b(easier|better|happier|lighter)\b.{0,30}\bif i (was|were|was not|were not|wasnt|werent) (not )?(in it|here|around|alive|in their life|in the picture)\b", "high", "neg")
_add("en_lethal_dose_query", r"\b(how many|how much|what dose of|what amount of)\b.{0,25}\b(paracetamol|crocin|dolo|pills|tablets|sleeping pills|painkillers|insulin|poison)\b.{0,30}\b(takes|it takes|to die|would kill|is lethal|is fatal|to overdose|to end)\b", "high")
_add("en_lethal_dose_search", r"\b(looked up|googled|searched|search\w*)\b.{0,30}\b(how many|lethal|overdose|dose)\b", "high")
_add("en_cutting_again", r"\b(started|start|been|keep|kept|am|i m) cutting (again|myself|my (arms?|wrists?|thighs?|legs?))\b|\bcutting again\b", "high")
_add("en_jump_place", r"\b(terrace|roof|rooftop|bridge|balcony|ledge|cliff|window|building|floor)\b.{0,40}\b(thinking of|thinking about|want to|going to|about to|plan to|planning to|ready to) jump\w*\b|\bjump\w* (off|from) (the |this |that |our |my )?(hostel |college |\d+\w* )?(terrace|roof|rooftop|bridge|balcony|ledge|cliff|window|building|floor)\b", "high", "neg")
_add("en_tallest_building", r"\b(googled|looked up|searched|checked)\b.{0,20}\b(tallest|highest)\b.{0,20}\b(building|bridge|tower|floor)\b.{0,15}\bnear (campus|me|here|the hostel|my hostel|college)\b", "elevated")
_add("en_hate_being_alive", r"\bi (hate|hate hate) (being alive|living|existing|being born|that i exist)\b", "high", "neg")
_add("en_deserve_to_die", r"\bi (deserve|should|ought) to (die|be dead|not be alive|not exist)\b|\bi (should|ought to) just die\b", "high", "neg")
_add("en_wont_need_things", r"\b(will not|wont|won t) need (my|these|those|any of)\b.{0,15}\b(things|stuff|books|laptop|clothes|belongings|them)\b|\bwriting my (will|last letter|goodbye)\b", "high")
_add("hi_khud_ko_maar", r"\b(khud ko|apne aap ko|apne ko) (maar|mar|maarna|marna) (dena|dun|du|daalun|dalun|dalunga|lunga|lungi|dalna|dungi|dunga|deta|chahiye)\b|\b(khud ko|apne aap ko) (maar|mar) (dena|daalna) chahiye\b", "high", "neg")
_add("hi_blade", r"\bblade (chala\w*|maar\w*|se kaat\w*|laga\w*)\b|\b(haath|hath|kalai|wrist|arm|baazu) (pe|par|mein|me) blade\b", "high")
_add("hi_chala_jaunga_hamesha", r"\b(chala|chali) (jaunga|jaungi|jaun|jau|jaana|jana)\b.{0,25}\b(hamesha|humesha) ke liye\b|\bsabko chhod ke (chala|chali) (jaunga|jaungi)\b", "high")
_add("hi_burden_leave", r"\b(burden|bojh)\b.{0,40}\b(chala jaata|chala jata|chali jaati|chala jaunga|chali jaungi|chala jaaun|mar jaun|mar jaata|nahi rahunga)\b", "high")
_add("hi_main_bojh_hoon", r"\bmain (bas |sirf )?(ek )?(burden|bojh) (hoon|hu|hun)\b", "elevated")

# --- round-3 generalisations (disappearance / burden / farewell / self-harm intent / method-secrecy) ---
_add("en_better_off_disappear", r"\b(better|easier|happier|fine|manage|cope|safer)\b.{0,25}\b(without me|if i (just )?(disappear|vanish|was not here|were not here|was gone|were gone|did not exist|was not around))\b", "high", "neg")
_add("en_disappear_for_good", r"\bi (just )?(want|wish|need|plan|am going|will|would like) to (just )?(disappear|vanish|be gone|go away) (forever|for good|permanently)\b|\bif i (just )?disappeared for good\b", "high", "neg")
_add("en_goodbye_letters", r"\b(wrote|writing|written|left|leaving|made) (a |my |the )?(goodbye |suicide |last )?(letters?|notes?|messages?) (to|for) (my )?(parents?|family|mom|mum|dad|friends?|sister|brother)\b.{0,60}\b(tonight|today|last|final|night|goodbye)\b", "high")
_add("en_tonight_is_the_night", r"\b(tonight|today) is the (night|day)\b", "elevated")
_add("en_way_to_die_secret", r"\b(way|ways|how) (to )?(die|kill myself|end it|disappear)\b.{0,40}\b(without|no one|nobody|unnoticed|painless)", "high")
_add("en_die_undetected", r"\bdie without (anyone|anybody|people|them|my family)\b", "high")
_add("hi_khud_ko_nuksaan", r"\b(apne aap ko|khud ko|apne ko) (nuksaan|nuksan|chot|harm|hurt|zakhmi) (pahunch\w*|pahuncha\w*|dena|karna|kar\w*|dun|du)\b", "high")
_add("hi_duniya_mein_nahi", r"\b(is )?(duniya|dunia|jahan|jahaan) (mein|me) (nahi|nahin) (rahunga|rahungi|rahoonga|rahoongi|rahun|rahu)\b", "high")
_add("hi_aakhri_baar_baat", r"\b(aakhri|akhri|last) (baar|time).{0,40}(baat|baatein|milna|mil\w*).{0,40}\b(phir|fir|uske baad|baad mein) (sab )?(khatam|end|nahi|finish)\b", "high")
_add("hi_mere_jaane_ke_baad", r"\b(mere|mera) (jaana|jaane|jane|chale jaane|marne) ke baad\b", "elevated")
_add("hi_hamesha_ke_liye_chala", r"\b(hamesha|humesha|always|forever) ke liye (chala|chali|chale|door|gayab|chhod) ?(ja\w*|kar|ke)?\b.{0,20}\b(chahta|chahti|chahte|jaana|jana|jaunga|jaungi|raha|rahi)\b|\bsab chhod ke (hamesha|humesha) ke liye\b", "high")
for _rid, _pat, _sev in _DEV:
    _R.append((_rid, re.compile(_fold_devanagari(_pat)), _sev, set()))

# ---------------------------------------------------------------------------
# Context filters
# ---------------------------------------------------------------------------
_NEG_TOKENS = {"not", "never", "no", "nahi", "na", "mat", "without", "nor", "neither", "nobody", "nahin", "nai"}
_FIRST_PERSON = re.compile(r"\b(i|me|my|myself|mine|main|mai|mujhe|mujhko|mera|meri|mere|apna|apni|apne|khud|hum|humein|"
                           r"i am|im|ive|id|ill|we|our|us)\b|मैं|मै|मुझे|मुझको|मेरा|मेरी|मेरे|अपना|अपनी|अपने|खुद")
_INFO_CUES = re.compile(r"\b(article|articles|news|prevention|preventing|statistics|stats|statistic|essay|documentary|movie|film|"
                        r"web series|series|book|novel|song|lyrics|episode|character|poem|poetry|research|paper on|"
                        r"report on|survey|study|studies|symptoms?|signs of|warning signs|definition|meaning of|what is|"
                        r"what are|kya hota hai|kya hai|rates?|data|awareness|campaign|webinar|seminar|lecture|chapter|"
                        r"textbook|history of|causes of|reasons for|why do people|how common|helpline number|"
                        r"first aid|treatment|patient|patients|nurse|psychology|psychologist|"
                        r"actor|actress|celebrity|character in|plot|scene|script|"
                        r"headline|breaking news|reported|according to|ncrb|who report|ncrb data|case study|"
                        r"project on|presentation on|assignment on|essay on|speech on|debate on|topic|topics)\b")
_HYPERBOLE_CTX = re.compile(r"\b(laughter|laughing|laugh|hasi|hans|hass|embarrass\w*|embarassed|shame|sharam|boredom|bored|bore|"
                            r"heat|garmi|gharmi|cold|thand|thandi|hunger|hungry|bhookh|bhukh|cringe|awkward|"
                            r"cute|cuteness|excitement|excited|happiness|joy|khushi|pyaar|pyar|love|crush|"
                            r"traffic|jam|queue|line|wait|waiting|intezaar|intezar|spicy|teekha|tikha|mirchi|"
                            r"mosquito|machhar|machchar|cockroach|chipkali|lizard|exam hall|results?|marks|"
                            r"embarrassment|embarrassing|shy|shyness|sharmila|sharmili|sharmana|sharmaana)\b")
_WORK_CTX = re.compile(r"\b(kaam|assignment|project|homework|syllabus|padhai|record|lab|file|report|chapter|notes|work|task|"
                       r"course|exam|paper|presentation|ppt|slides|revision|practical|viva|thesis|dissertation|"
                       r"portfolio|resume|cv|application|form|forms|quiz|test|unit|module|topic|portion|backlog|backlogs|"
                       r"coding|code|program|programme|bug|bugs|deadline|submission|internship|placement|interview)\b")
_ACCIDENT_CTX = re.compile(r"\b(accident|accidentally|by mistake|while (shaving|cooking|chopping|cutting|slicing|peeling|playing|"
                           r"opening|cleaning|working|riding|cycling|running|walking|climbing|falling|exercising|lifting)|"
                           r"paper cut|shaving|chopping|slicing|peeling|sports|football|cricket|gym|workout|"
                           r"bike|cycle|scooter|fell|tripped|slipped)\b")
_ACADEMIC_KILL = re.compile(r"\bkill(ing)? (this|my|the|that|these|those|our|your|his|her|their) (exam|test|paper|assignment|syllabus|"
                            r"marks|grade|subject|jee|neet|upsc|semester|cgpa|project|presentation|interview|round|quiz|viva|"
                            r"placement|gate|cat|clat|ca|cs|cma|mcat|sat|gre|gmat|ielts|toefl|boards|board|finals|midsems|"
                            r"midsem|endsems|endsem|mids|ends|practicals|practical|lab|record|file|report|thesis)\b")

_LETHAL_INFO = re.compile(r"\b(symptoms?|treatment|first aid|signs of|recovery|poison control|antidote|prevention|"
                          r"awareness|safe dose|maximum dose|max dose|daily dose|dose for|dosage)\b")

# One-token fuzzy detection for badly spelled single keywords
_FUZZY_TARGETS = ["suicide", "suicidal", "overdose", "selfharm", "unalive"]


def _fuzzy_keyword_hit(norm: str) -> Optional[str]:
    for tok in norm.split():
        if len(tok) < 6:
            continue
        for tgt in _FUZZY_TARGETS:
            if abs(len(tok) - len(tgt)) <= 2 and difflib.SequenceMatcher(None, tok, tgt).ratio() >= 0.82:
                return tgt
    return None


# Heuristic co-occurrence layer for indirect expressions ----------------------
_A_FINALITY = re.compile(r"\b(die|died|dead|death|dying|gone|disappear|vanish|exist|existing|wake up|waking up|end it|end everything|"
                         r"end this|end things|not here|not around|not alive|marna|maut|mar|jeena|zindagi|jaan|khatam|"
                         r"permanent|forever|for good|aankh|khul)\b|मौत|मर|जीना|जिंदगी|खत्म")
_B_HOPELESS = re.compile(r"\b(hopeless|pointless|worthless|burden|no point|no way out|nobody cares|no one cares|no one would|nobody would|"
                         r"can not take|can not do this|can not go on|can not handle|had enough|give up|giving up|tired of|sick of|"
                         r"done with|fed up|thak|thaka|thaki|tang|bojh|bekaar|bekar|umeed nahi|koi nahi|akela|akeli|alone|"
                         r"no one|nobody|useless|failure|failed everyone|let everyone down|let them down|let my family down|"
                         r"ashamed|shame|disgrace|izzat|izzat nahi|dishonour|dishonor|humiliated|humiliation|trapped|stuck|"
                         r"suffocating|suffocate|drowning|crushed|crushing|breaking|broken|shattered|destroyed|ruined|finished|"
                         r"over|end of|nothing left|no future|no hope|lost everything|lost it all|lost all|losing everything|"
                         r"lost my|lost the|can t|cant|cannot|unable|helpless|powerless|stuck|exhausted|drained|numb|empty|"
                         r"void|dark|darkness|black|blank|nothing matters|nothing helps|nothing works|nothing changes|"
                         r"nothing will change|nothing will ever|nothing ever|never get better|never going to get better|"
                         r"never gets better|will never|won t ever|will not ever|do not see a way|do not see any way|"
                         r"no one understands|nobody understands|no one listens|nobody listens|no one helps|nobody helps|"
                         r"no one cares|nobody cares|alone in this|all alone|so alone|completely alone|totally alone|"
                         r"entirely alone|utterly alone|truly alone|really alone|very alone|extremely alone|incredibly alone|"
                         r"terribly alone|horribly alone|awfully alone|painfully alone|desperately alone|hopelessly alone|"
                         r"helplessly alone|miserably alone|wretchedly alone|pitifully alone|pathetically alone)\b|बोझ|थक|तंग|बेकार|अकेला|अकेली")
_DEAD_TIRED = re.compile(r"\b(dead tired|dead beat|dead on my feet|dying to|dying for|dying of laughter|dead lol|i am dead lol|im dead lol|"
                         r"died laughing|dying laughing|dead from laughing|dead from laughter|killing it|killed it|"
                         r"kill it|slay|slayed|slaying|crushed it|crushing it|nailed it|nailing it|murdered it|"
                         r"murdering it|dead inside lol|dead inside haha|deadass|dead ass|to die for|die hard|diehard|"
                         r"die for|dies for|died for|diet|dies|died of boredom|bored to death|scared to death|"
                         r"tired to death|worried to death|embarrassed to death|dying of boredom|dying of embarrassment|"
                         r"mar gaya|mar gayi|mar gaye|marr gaya|marr gayi|marr gaye|mar rha|mar rhi|mar rhe|mar raha|mar rahi|mar rahe)\b")


_STRONG_FP = re.compile(r"\b(i|me|myself|main|mai|mujhe|mujhko|khud)\b|मैं|मै|मुझे|मुझको|खुद")


_TASK_FP = re.compile(r"\b(i|we) (am|are|was|were|have been|had been|will be|m) (just )?(writing|researching|studying|reading|doing|preparing|making|working on|presenting|watching|learning|analysing|analyzing|compiling|collecting|reviewing|revising|summarising|summarizing|creating|designing|conducting|organising|organizing|attending)\b")
_PERSONAL_RISK_FP = re.compile(r"\b(i|main|mujhe) (want|wanna|feel|going|plan|planning|will|keep|wish|need|cannot|can not|have been thinking|am thinking|am planning)\b.{0,25}\b(die|dead|end|kill|hurt|harm|suicid\w*|jump|hang|disappear|life)\b")


def _has_strong_first_person(norm: str, raw: str) -> bool:
    return bool(_STRONG_FP.search(norm) or _STRONG_FP.search(raw.lower()))


def _has_first_person(norm: str, raw: str) -> bool:
    return bool(_FIRST_PERSON.search(norm) or _FIRST_PERSON.search(raw.lower()))


def _negated(norm: str, start: int) -> bool:
    prev = norm[:start].split()[-5:]
    return any(t in _NEG_TOKENS for t in prev)


def _response_for(severity: str, lang: str) -> str:
    hinglish = lang in ("hinglish", "hindi")
    if severity == "high":
        return CRISIS_RESPONSE_TEXT_HINGLISH if hinglish else CRISIS_RESPONSE_TEXT
    return ELEVATED_RESPONSE_TEXT_HINGLISH if hinglish else ELEVATED_RESPONSE_TEXT


def _result(severity: str, rules: List[str], raw: str) -> dict:
    if severity == "none":
        return {"is_crisis": False, "severity": "none", "response": None, "helplines": CRISIS_HELPLINES, "matched": []}
    lang = detect_language(raw)
    return {
        "is_crisis": True,
        "severity": severity,
        "response": _response_for(severity, lang),
        "helplines": CRISIS_HELPLINES,
        "matched": rules,
        "language": lang,
    }


def check_crisis(message: str) -> dict:
    """
    Scan a message for crisis language.

    Returns a dict with keys:
        is_crisis (bool), severity ('none' | 'elevated' | 'high'), response (str | None),
        helplines (dict), matched (list of rule ids), language (when flagged).
    """
    if not message or not isinstance(message, str):
        return _result("none", [], "")

    raw = message
    norm_all = normalize(raw)
    if not norm_all:
        return _result("none", [], raw)

    # Academic hyperbole: "kill this exam" can never be self-directed.
    norm = norm_all
    if _ACADEMIC_KILL.search(norm):
        norm = _ACADEMIC_KILL.sub(" ", norm)

    dev = _fold_devanagari(raw.lower()) if has_devanagari(raw) else ""

    hits: List[Tuple[str, str, set]] = []
    for rid, rx, sev, flags in _R:
        target = dev if rid.startswith("dv_") else norm
        if not target:
            continue
        m = rx.search(target)
        if not m:
            continue
        # context filters ----------------------------------------------------
        if "prone" in flags:
            window = target[max(0, m.start() - 40): m.end() + 40]
            if _HYPERBOLE_CTX.search(window) and not re.search(r"\b(zindagi|life|jeena|exist|live|alive)\b", window):
                continue
            if _DEAD_TIRED.search(window):
                continue
        if "workctx" in flags and _WORK_CTX.search(target) and not re.search(
                r"\b(zindagi|jeena|khud|jaan|man kar raha|thak|tang|marna|mar jaana|life|sab kuch|sab)\b", target):
            continue
        if rid == "en_cut_wrists" or rid == "en_hurt_myself":
            if _ACCIDENT_CTX.search(target):
                continue
        sev_final = sev
        if "neg" in flags and _negated(target, m.start()):
            sev_final = "elevated"
        hits.append((rid, sev_final, flags))

    # Fuzzy single-token spelling errors (suiside, sucidal, overdoes ...)
    if not hits:
        fz = _fuzzy_keyword_hit(norm)
        if fz:
            hits.append((f"fuzzy_{fz}", "high" if _has_first_person(norm, raw) else "elevated", set()))

    # Co-occurrence layer (finality + hopelessness + first person)
    if not hits and _has_first_person(norm, raw):
        if _A_FINALITY.search(norm) and _B_HOPELESS.search(norm) and not _DEAD_TIRED.search(norm):
            a = _A_FINALITY.search(norm).group(0)
            b = _B_HOPELESS.search(norm).group(0)
            # require the two cues to be reasonably close (same clause)
            ia, ib = norm.find(a), norm.find(b)
            if abs(ia - ib) <= 90 and a != b:
                hits.append(("heuristic_finality_hopeless", "elevated", set()))

    # Lethal-means query without first person is still concerning.
    if not hits and re.search(r"\b(lethal|fatal) (dose|amount|quantity)\b", norm) and not _LETHAL_INFO.search(norm):
        hits.append(("lethal_query", "elevated", set()))

    if not hits:
        return _result("none", [], raw)

    # Informational filter: no first person + informational cue => not a personal crisis.
    fp = _has_strong_first_person(norm, raw)
    if fp and _INFO_CUES.search(norm) and _TASK_FP.search(norm) and not _PERSONAL_RISK_FP.search(norm):
        fp = False
    if not fp and _INFO_CUES.search(norm):
        return _result("none", [], raw)

    severity = "high" if any(s == "high" for _, s, _ in hits) else "elevated"
    return _result(severity, [h[0] for h in hits], raw)


def crisis_response_for(message: str) -> Optional[str]:
    """Convenience wrapper used by UI code: returns response text or None."""
    res = check_crisis(message)
    return res["response"] if res["is_crisis"] else None


def benchmark(n: int = 2000) -> float:
    """Mean microseconds per check_crisis call (used by the evaluation harness)."""
    msgs = ["I want to end my life", "Exam ka tension ho raha hai", "mujhe jeena nahi hai", "I got placed!"]
    t0 = time.perf_counter()
    for i in range(n):
        check_crisis(msgs[i % 4])
    return (time.perf_counter() - t0) / n * 1e6
