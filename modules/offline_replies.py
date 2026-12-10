"""
Offline (tier-5) CBT reply engine.

Fixes finding D8: the old offline tier produced only 4 distinct English replies and never
answered Hinglish in Hinglish.  This engine picks a reply from a topic x language x emotion
bank, varies it deterministically by message hash, and always satisfies the format rules:
under 200 words, no bullet lists, exactly one reflective question.
"""

import re
import zlib
from typing import Optional

from modules.text_normalizer import normalize, detect_language

# topic -> keyword regex (checked on normalised text, in priority order)
_TOPICS = [
    ("exam", r"exam|exams|test|marks|grade|padhai|study|studying|paper|viva|result|results|backlog|syllabus|revision|cgpa|sgpa|jee|neet|upsc|gate|endsem|midsem|semester"),
    ("career", r"career|placement|placements|job|jobs|internship|interview|resume|naukri|offer|package|campus|hiring|rejected from|rejection"),
    ("family", r"family|parents?|ghar|mummy|papa|mom|dad|sharma ji|izzat|rishtedar|relatives?|expectations?|pressure from|ghar wale|ghar walon"),
    ("lonely", r"alone|lonely|hostel|friends?|akela|akeli|koi nahi|roommate|homesick|miss home|ghar ki yaad|no one to talk|nobody to talk"),
    ("sleep", r"sleep|neend|nind|insomnia|so nahi|raat|night|awake|jaag"),
    ("breakup", r"breakup|break up|heartbreak|relationship|ex|girlfriend|boyfriend|dhokha|judai|crush|pyaar|pyar"),
    ("money", r"money|paise|fees|fee|loan|financial|stipend|rent|debt|afford|scholarship"),
    ("focus", r"focus|procrastinat\w*|concentrat\w*|dhyan|distract\w*|phone|motivation|lazy|aalas|mann nahi lagta|man nahi lagta"),
    ("burnout", r"burnout|burnt out|exhausted|drained|thak|thaka|thaki|tired|overwork\w*|no energy"),
    ("anxiety", r"anxiety|anxious|panic|nervous|worried|worry|overthink\w*|ghabra\w*|darr|dar|tension|stress|stressed|chinta"),
    ("good", r"happy|selected|placed|passed|cleared|good news|khush|mast|great news|won|promoted"),
]
_TOPIC_RX = [(t, re.compile(r"\b(" + p + r")\b")) for t, p in _TOPICS]

_EMO_EN = {
    "sadness": "It sounds like a lot of sadness is sitting with you",
    "fear": "It sounds like worry is taking up a lot of space in your mind",
    "anger": "It sounds like you are carrying real frustration",
    "joy": "I can feel the good energy in what you shared",
    "surprise": "That sounds like it caught you completely off guard",
    "disgust": "That sounds genuinely unpleasant to deal with",
    "neutral": "Thank you for sharing that with me",
}
_EMO_HI = {
    "sadness": "Aapki baat sunke lagta hai dil par kaafi bhaari bojh hai",
    "fear": "Lagta hai chinta aapke dimaag mein bahut jagah le rahi hai",
    "anger": "Lagta hai aap andar se kaafi frustrated feel kar rahe hain",
    "joy": "Aapki baat mein achhi energy mehsoos ho rahi hai",
    "surprise": "Ye sunke lagta hai aap ekdum hairaan reh gaye",
    "disgust": "Ye sach mein kaafi unpleasant situation lagti hai",
    "neutral": "Ye share karne ke liye shukriya",
}

# (body, question) per topic.  3 variants each for English and Hinglish.
_EN = {
    "exam": [
        ("Exam pressure can make one bad paper feel like a verdict on your whole worth, but it is only one data point. Try a slow breath in for four and out for six, then pick the smallest chunk of the syllabus you can finish in twenty minutes.",
         "Which single topic would feel easiest to start with right now?"),
        ("When the syllabus feels like a mountain, the brain jumps to worst-case stories. Writing the three most urgent topics on paper and ignoring the rest for tonight often shrinks the panic a lot.",
         "What would those three topics be for you?"),
        ("Your marks measure one exam, not your intelligence or your future. A short walk and a glass of water before the next study block can steady your focus more than another hour of forcing it.",
         "What is one thing that helped you stay calm during a past exam season?"),
    ],
    "career": [
        ("Placement season makes everyone compare, and rejections sting even when they say little about your ability. Each interview is practice that sharpens the next one, so a short note on what you would do differently is more useful than replaying it.",
         "What is one skill or project you feel proud of that we could build on?"),
        ("Career uncertainty feels heavy because the future looks like one single path. Most people end up on routes they did not plan, and small steps like updating your resume or speaking to one senior can restore a sense of movement.",
         "Which small step could you take this week?"),
        ("Waiting for offers can feel like your life is on hold. It may help to separate what you can control, like preparation and applications, from what you cannot, like hiring decisions.",
         "What is one thing in your control that you could do today?"),
    ],
    "family": [
        ("Wanting to make your family proud while also staying true to yourself is a real tension, and it is normal to feel torn. Their expectations usually come from love and worry, even when they land as pressure.",
         "What is one honest feeling you wish they could understand about what you are going through?"),
        ("Carrying family expectations on top of your own can feel exhausting. You are allowed to respect them and still have limits and needs of your own.",
         "If you could say one calm sentence to them, what would it be?"),
        ("Comparisons with other students at home can hurt, even when nobody means harm. Your pace and your path are yours, and they do not have to match anyone else's.",
         "Is there one person in the family who tends to listen to you more gently?"),
    ],
    "lonely": [
        ("Hostel life can feel isolating even in a crowd, and plenty of students quietly feel the same way. Small low-pressure moments like sharing a chai or sitting in the common room for ten minutes can slowly open doors.",
         "Is there one person you could say a simple hello to today?"),
        ("Missing home and feeling unseen at the same time is hard. Feeling lonely does not mean something is wrong with you, it means you need connection, and that is very human.",
         "What is one small thing that makes you feel a little less alone?"),
        ("Loneliness tends to tell us that nobody wants to hear from us, which is rarely true. A short call to someone from home, or joining one club activity, can shift that feeling a little.",
         "Who is someone you would feel comfortable messaging today?"),
    ],
    "sleep": [
        ("A racing mind at night is very common, especially in exam weeks. Putting the phone away an hour before bed, writing your worries on paper, and doing slow breathing in bed can help your body understand it is safe to rest.",
         "What thoughts tend to show up most when you try to sleep?"),
        ("Poor sleep makes every worry feel louder the next day. Keeping a fixed wake-up time and avoiding screens in bed often helps more than trying to force sleep.",
         "What does your usual hour before bed look like?"),
        ("When sleep will not come, lying there frustrated can make it worse. Getting up for ten quiet minutes with dim light, then trying again, can reset things gently.",
         "What usually keeps your mind busy at night?"),
    ],
    "breakup": [
        ("Heartbreak hurts in a very real way, and grieving a relationship is not weakness. Give yourself permission to feel it, lean on one trusted friend, and take a break from checking their profiles for a while.",
         "What do you need most from the people around you right now?"),
        ("Being left or betrayed can shake your sense of worth, but their decision is not a measure of your value. Healing is rarely a straight line, and bad days do not erase your progress.",
         "What is one small thing you could do for yourself today?"),
        ("The days after a breakup often feel strangely empty. Filling a little of that space with a walk, music, or a hobby you set aside can be gentle and helpful.",
         "What is something you used to enjoy before the relationship?"),
    ],
    "money": [
        ("Money worries can sit on your chest all day, and many students deal with them quietly. Listing exact amounts and deadlines often feels less scary than the vague fear, and your college may have scholarship or fee-relief offices worth asking.",
         "What feels like the most urgent money issue right now?"),
        ("Financial stress can make everything else feel harder. Breaking it into what is due this month and what can wait gives you a clearer picture to act on.",
         "Is there one person or office you could ask for guidance this week?"),
        ("Feeling pressure about fees or family finances is more common than people admit. You do not have to solve all of it today, only the next small step.",
         "What would be the first step that feels doable?"),
    ],
    "focus": [
        ("Struggling to focus often says more about stress and tiredness than about laziness. Try a twenty-five minute timer with your phone in another room, then a five minute break, and celebrate finishing even one round.",
         "What usually pulls your attention away first?"),
        ("Starting is the hardest part, so shrink the task until it is almost silly, like opening the book and reading one page. Momentum usually follows.",
         "What is the tiniest first step you could take for your most important task?"),
        ("Procrastination is often a way of avoiding an uncomfortable feeling, not a character flaw. Naming the feeling, whether it is fear or boredom, can loosen its hold.",
         "What feeling shows up right before you put the task off?"),
    ],
    "burnout": [
        ("Being exhausted after long stretches of pushing yourself is a signal, not a failure. Rest is part of studying well, so a proper break, some sunlight, and a lighter day can help you recharge.",
         "When did you last do something just for fun?"),
        ("Burnout builds slowly when we ignore our limits for too long. Cutting one non-essential commitment and protecting a full night of sleep can start to turn it around.",
         "What is one thing you could say no to this week?"),
        ("When everything feels like too much, shrinking the day to the two or three things that matter most can bring relief.",
         "What are the two things that matter most for you today?"),
    ],
    "anxiety": [
        ("Anxiety makes the body feel like danger is near even when you are safe. Try the 5-4-3-2-1 grounding exercise: name five things you see, four you can touch, three you hear, two you smell and one you taste.",
         "What is the thought that is making things feel most intense right now?"),
        ("Racing thoughts tend to calm when the body slows down first. A few rounds of breathing in for four and out for six can help your system settle.",
         "Where do you notice the worry most in your body?"),
        ("Worry often jumps to the worst outcome, but the mind is predicting, not reporting facts. Writing down what you know for sure and what you are guessing can create some distance.",
         "What is the worry you keep coming back to?"),
    ],
    "good": [
        ("That is wonderful to hear, and you earned the moment. It is worth pausing to enjoy it instead of rushing to the next worry.",
         "How would you like to celebrate this?"),
        ("What a lovely update. Noticing your own effort here can be a good reminder for harder days.",
         "What part of this are you most proud of?"),
        ("I am really glad for you. Good days like this are worth remembering when stress returns.",
         "Who would you like to share this news with first?"),
    ],
    "generic": [
        ("Thank you for trusting me with this. Whatever you are feeling is valid, and taking one slow breath can quiet the noise a little before we look at it together.",
         "What feels like the heaviest part of this for you right now?"),
        ("I am here and listening. Sometimes just putting things into words makes them a bit lighter.",
         "What would you like to focus on first?"),
        ("It takes courage to say how you are really doing. We can go at whatever pace feels comfortable for you.",
         "What would feel most helpful from this conversation?"),
    ],
}

_HI = {
    "exam": [
        ("Exam ka pressure ek kharab paper ko poori zindagi ka faisla bana deta hai, jabki wo sirf ek data point hai. Chaar ginti mein saans andar aur chhe mein bahar karke dekhiye, phir syllabus ka sabse chhota hissa chuniye jo bees minute mein ho sake.",
         "Abhi kaun sa ek topic sabse aasan lagega shuru karne ke liye?"),
        ("Jab syllabus pahaad jaisa lagta hai to dimaag sabse bura socha hua dikhane lagta hai. Aaj raat ke liye sirf teen zaroori topics kagaz par likh lijiye aur baaki chhod dijiye, panic kaafi kam hota hai.",
         "Wo teen topics aapke liye kaun se honge?"),
        ("Aapke marks sirf ek exam ko naapte hain, aapki kabiliyat ko nahi. Agle study block se pehle thodi der tehal kar paani pi lena zabardasti padhne se zyada kaam aata hai.",
         "Pichhle exam season mein aapko shant rehne mein kya madad karta tha?"),
    ],
    "career": [
        ("Placement season mein sab ek dusre se compare karte hain aur rejection chubhta hai, chahe wo aapki kabiliyat ke baare mein kuch na kehta ho. Har interview agle ke liye practice hai, isliye bas ye note kar lijiye ki agli baar kya alag karenge.",
         "Aapka koi aisa skill ya project hai jis par aapko garv ho?"),
        ("Career ki uljhan isliye bhaari lagti hai kyunki future ek hi raaste jaisa dikhta hai. Zyadatar log un raaston par pahunchte hain jo unhone plan nahi kiye the, aur chhote kadam jaise resume update karna ya kisi senior se baat karna aage badhne ka ehsaas dete hain.",
         "Is hafte aap kaun sa ek chhota kadam utha sakte hain?"),
        ("Offers ka intezaar zindagi ko pause jaisa bana deta hai. Jo aapke haath mein hai, jaise taiyaari aur applications, use un cheezon se alag rakhiye jo nahi hai, jaise hiring ka faisla.",
         "Aaj aap apne control wali kaun si ek cheez kar sakte hain?"),
    ],
    "family": [
        ("Apne parivaar ko garv dilana aur khud ke saath sachcha rehna dono chahna ek asli kashmakash hai, aur pareshan hona bilkul natural hai. Unki umeedein aksar pyaar aur chinta se aati hain, bhale hi dabav jaisi lagein.",
         "Wo kaun si ek sachchi baat hai jo aap chahte hain ki ghar wale samjhein?"),
        ("Apni umeedon ke upar ghar ki umeedon ka bojh uthana thaka deta hai. Aap unki izzat karte hue bhi apni seema aur zarooratein rakh sakte hain.",
         "Agar aap unse ek shant vakya keh sakein to wo kya hoga?"),
        ("Ghar par doosre bachon se tulna dukh deti hai, bhale kisi ka irada bura na ho. Aapki raftaar aur aapka raasta aapka apna hai, use kisi aur jaisa hone ki zaroorat nahi.",
         "Ghar mein koi ek vyakti hai jo aapko narmi se sunta hai?"),
    ],
    "lonely": [
        ("Hostel mein bheed ke beech bhi akela mehsoos hona bahut aam hai, aur kaafi students chupchap yehi jhelte hain. Chai share karna ya common room mein das minute baithna jaise chhote kadam dheere dheere raaste kholte hain.",
         "Kya aaj koi ek insaan hai jise aap simple sa hello keh sakein?"),
        ("Ghar ki yaad aur kisi ke na samajhne ka ehsaas saath aaye to mushkil hota hai. Akela lagna galat hone ki nishani nahi, ye sirf connection ki zaroorat hai, aur ye bahut insaani hai.",
         "Wo kaun si chhoti cheez hai jo aapko thoda kam akela mehsoos karati hai?"),
        ("Akelapan aksar kehta hai ki kisi ko aapki parwah nahi, jo kam hi sach hota hai. Ghar par ek chhota sa call ya kisi club ki ek activity us ehsaas ko thoda badal sakti hai.",
         "Aaj kis ko message karna aapko aaramdayak lagega?"),
    ],
    "sleep": [
        ("Raat ko dimaag ka daudna exam ke dinon mein bahut aam hai. Sone se ek ghanta pehle phone door rakhna, chintayein kagaz par likhna aur bistar mein dheemi saans lena sharir ko batata hai ki ab aaram karna safe hai.",
         "Sone ki koshish karte waqt kaun se vichaar sabse zyada aate hain?"),
        ("Kam neend se agle din har chinta aur badi lagti hai. Roz ek fixed waqt par uthna aur bistar mein screen na dekhna zabardasti neend lane se zyada madad karta hai.",
         "Sone se pehle ka aapka aam ek ghanta kaisa hota hai?"),
        ("Jab neend na aaye aur aap bistar mein jhunjhlate rahein to halat aur kharab hoti hai. Das minute ke liye uthkar halki roshni mein shant baithna aur phir dobara koshish karna dheere se reset kar sakta hai.",
         "Raat ko aksar aapka dimaag kis baat mein laga rehta hai?"),
    ],
    "breakup": [
        ("Dil tootne ka dard sach mein hota hai, aur kisi rishte ka sog manana kamzori nahi hai. Khud ko mehsoos karne ki ijazat dijiye, ek bharosemand dost par bharosa kijiye aur kuch samay unki profile dekhna band kijiye.",
         "Abhi aapko apne aaspaas ke logon se sabse zyada kis cheez ki zaroorat hai?"),
        ("Chhod diye jaane ya dhokha milne se khud par bharosa hilta hai, par unka faisla aapki keemat ka paimana nahi hai. Theek hona seedhi line mein nahi hota, aur kharab din aapki pragati mita nahi dete.",
         "Aaj aap apne liye kaun si ek chhoti cheez kar sakte hain?"),
        ("Breakup ke baad ke din ajeeb se khaali lagte hain. Us khaali jagah ko thoda tehalne, gaane ya kisi purane shauk se bharna narmi se madad kar sakta hai.",
         "Rishte se pehle aapko kya karna pasand tha?"),
    ],
    "money": [
        ("Paison ki chinta poore din seene par bojh jaisi rehti hai, aur kaafi students ise chupchap jhelte hain. Exact amounts aur deadlines likhna us dhundhle dar se kam daravna lagta hai, aur aapke college mein scholarship ya fee ke liye office ho sakta hai jahan poochna faayda de.",
         "Abhi sabse zaroori paison ki baat kaun si lagti hai?"),
        ("Aarthik tension baaki sab kuch bhi mushkil bana deti hai. Ise is mahine ki dues aur jo ruk sakta hai mein baantne se saaf tasveer milti hai.",
         "Is hafte kisi ek insaan ya office se salah le sakte hain kya?"),
        ("Fees ya ghar ke kharch ka dabav jitna log maante hain usse zyada aam hai. Aapko aaj sab hal nahi karna, bas agla chhota kadam uthana hai.",
         "Wo kaun sa pehla kadam hoga jo karne laayak lage?"),
    ],
    "focus": [
        ("Dhyan na lagna aksar aalas se zyada thakaan aur stress ki baat hoti hai. Phone doosre kamre mein rakhkar pachchees minute ka timer lagaiye, phir paanch minute ka break, aur ek round poora karne ko bhi jeet maniye.",
         "Sabse pehle aapka dhyan aam taur par kis cheez se bhatakta hai?"),
        ("Shuru karna sabse mushkil hota hai, isliye kaam ko itna chhota kar dijiye ki hansi aaye, jaise bas kitaab kholkar ek page padhna. Gati ke saath baaki aasaan ho jata hai.",
         "Aapke sabse zaroori kaam ka sabse chhota pehla kadam kya hoga?"),
        ("Taalna aksar kisi asuvidha wali bhavna se bachne ka tarika hota hai, charitra ki kami nahi. Us bhavna ko naam dena, chahe darr ho ya bore hona, uski pakad dheeli karta hai.",
         "Kaam taalne se pehle kaun si bhavna aati hai?"),
    ],
    "burnout": [
        ("Lambe samay tak khud ko dhakelne ke baad thak jana ek sanket hai, asafalta nahi. Aaraam bhi achhi padhai ka hissa hai, isliye ek sahi break, thodi dhoop aur halka din aapko recharge kar sakta hai.",
         "Aakhri baar aapne kuch sirf maze ke liye kab kiya tha?"),
        ("Burnout dheere dheere banta hai jab hum apni seema ko bahut din tak andekha karte hain. Ek gair zaroori zimmedari kam karna aur poori raat ki neend bachana ise palatne ki shuruaat ho sakta hai.",
         "Is hafte aap kis cheez ko na keh sakte hain?"),
        ("Jab sab kuch zyada lage to din ko un do teen cheezon tak simit kar dena jo sabse zaroori hain raahat deta hai.",
         "Aaj aapke liye wo do sabse zaroori cheezein kaun si hain?"),
    ],
    "anxiety": [
        ("Anxiety mein sharir ko aisa lagta hai jaise khatra paas hai, bhale hi aap safe hon. 5-4-3-2-1 grounding try kijiye: paanch cheezein dekhiye, chaar chhuiye, teen sunie, do soonghiye aur ek ka swaad lijiye.",
         "Abhi kaun sa vichaar sabse zyada tez mehsoos ho raha hai?"),
        ("Daudte vichaar tab shant hote hain jab pehle sharir dheema ho jaye. Chaar ginti mein saans andar aur chhe mein bahar, kuch baar karne se system thehar jata hai.",
         "Aapko chinta sharir mein sabse zyada kahan mehsoos hoti hai?"),
        ("Chinta aksar sabse bura nateeja dikhati hai, par dimaag andaza laga raha hota hai, sach nahi bata raha. Jo pakka pata hai aur jo sirf andaza hai, use alag likhne se thodi doori ban jaati hai.",
         "Wo kaun si chinta hai jo baar baar lautkar aati hai?"),
    ],
    "good": [
        ("Ye sunke bahut achha laga, aur ye pal aapne kamaya hai. Agle tension par bhaagne se pehle isse thoda enjoy kar lena zaroori hai.",
         "Aap ise kaise celebrate karna chahenge?"),
        ("Bahut pyaari khabar hai. Isme apni mehnat ko notice karna kathin dinon mein yaad rakhne layak hota hai.",
         "Is mein aapko sabse zyada kis baat par garv hai?"),
        ("Main sach mein aapke liye khush hoon. Aise din tab yaad rakhne chahiye jab stress wapas aaye.",
         "Ye khabar sabse pehle aap kise batana chahenge?"),
    ],
    "generic": [
        ("Mujh par bharosa karke ye batane ke liye shukriya. Jo bhi aap mehsoos kar rahe hain wo jaayaz hai, aur ek dheemi saans shor ko thoda shant kar sakti hai, phir hum ise saath dekhenge.",
         "Abhi aapko is mein sabse bhaari hissa kaun sa lagta hai?"),
        ("Main yahin hoon aur sun raha hoon. Kabhi kabhi baat ko shabdon mein rakhna hi use halka kar deta hai.",
         "Aap sabse pehle kis baat par dhyan dena chahenge?"),
        ("Apna haal sach mein batana himmat maangta hai. Hum us raftaar se chalenge jo aapko aaramdayak lage.",
         "Is baatcheet se aapko sabse zyada kya madad lagegi?"),
    ],
}


def detect_topic(text: str) -> str:
    norm = normalize(text, canon_hinglish=False)
    for topic, rx in _TOPIC_RX:
        if rx.search(norm):
            return topic
    return "generic"


def get_offline_reply(user_message: str, emotion: str = "neutral", language: Optional[str] = None,
                      variant: Optional[int] = None) -> str:
    """Return a structured, language-matched CBT reply (no network).  Deterministic per message."""
    lang = language or detect_language(user_message or "")
    topic = detect_topic(user_message or "")
    bank = _HI if lang in ("hinglish", "hindi") else _EN
    emo_map = _EMO_HI if lang in ("hinglish", "hindi") else _EMO_EN
    variants = bank[topic]
    idx = variant if variant is not None else zlib.crc32((user_message or "").encode("utf-8")) % len(variants)
    body, question = variants[idx % len(variants)]
    opener = emo_map.get(emotion, emo_map["neutral"])
    if topic == "good" and emotion in ("joy", "neutral", "surprise"):
        opener = emo_map["joy"]
    sep = ". " if not opener.endswith(".") else " "
    return f"{opener}{sep}{body} {question}"
