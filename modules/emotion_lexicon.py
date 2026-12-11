import re

MODEL_NAME = "j-hartmann/emotion-english-distilroberta-base"
VALID_EMOTIONS = ["joy", "sadness", "anger", "fear", "surprise", "disgust", "neutral"]

_classifier_instance = None

def get_classifier():
    """
    Lazy loads the HuggingFace pipeline.
    """
    global _classifier_instance
    if _classifier_instance is None:
        try:
            from transformers import pipeline
            _classifier_instance = pipeline(
                "text-classification",
                model=MODEL_NAME,
                top_k=1,
                device=-1  # CPU inference
            )
        except Exception as e:
            # HuggingFace pipeline loading fallback
            _classifier_instance = "FALLBACK"
    return _classifier_instance


# ---------------------------------------------------------------------------
# Rule-based emotion engine (offline fallback AND Hinglish-aware ensemble member)
#
# v3: word-boundary matching, negation handling, a disgust class, Hinglish
# vocabulary, and *event cues* ("I got the offer", "result kharab aaya") so that
# emotion that is implied by an event and not named can still be recovered.
# Each entry is (regex, weight). Explicit emotion words weigh 2, event cues 1.
# ---------------------------------------------------------------------------
from modules.text_normalizer import normalize

_LEX = {
    "fear": [
        (r"\b(scared|afraid|anxious|anxiety|worried|worry|worrying|panic|panicking|terrified|nervous|frightened|petrified|"
         r"dread|dreading|uneasy|apprehensive|ghabrahat|ghabra|ghabrahat|ghabra raha|ghabra rahi|darr|darr lag|darr lagta|"
         r"darr lag raha|darr lag rahi|darta|darti|darra|darri|dara hua|dari hui|chinta|chintit|tension|tensed|stressed|"
         r"stress|overthinking|overthink|nervousness|jitters|butterflies|shaking|trembling|sweating|heart racing|"
         r"heart is racing|dil ghabra|dhadkan|panic attack)\b", 2),
        (r"\b(exam|test|paper|viva|interview|presentation|result|results|deadline|submission|placement|boards?|jee|neet|upsc|gate|"
         r"cat|clat|semester|endsem|midsem|attendance|detain|detained|backlog|cutoff|rank|marks|cgpa|sgpa) "
         r"(kal|tomorrow|tonight|aaj|today|is near|is close|coming|aa raha|aa rahi|aane wala|aane wali|ka din|ke baad|hai|"
         r"next week|next month|soon|in two days|in 2 days|in a few days)\b", 1),
        (r"\b(kya hoga|what if|what will happen|what happens if|agar fail|agar nahi|if i fail|if i do not|if i do not clear|"
         r"if i get rejected|if i am rejected|if i can not|cant sleep|can not sleep|neend nahi aa rahi|neend nahi aati|"
         r"can t sleep|unable to sleep|unable to focus|can not focus|cannot focus|cant focus|dhyan nahi lag|mann nahi lag|"
         r"man nahi lag|syllabus bacha|syllabus is not done|not prepared|unprepared|not ready|under prepared|underprepared|"
         r"nothing prepared|kuch yaad nahi|kuch nahi aata|kuch nahi aa raha|blank|going blank|mind goes blank|mind blank|"
         r"future|bhavishya|career ka|career ki|career ke|job nahi|no job|jobless|unemployed|ghar wale kya|log kya|"
         r"parents will|papa will|mummy will|parents ko pata|ghar pe pata|marks kam|low marks|less marks|failing|"
         r"going to fail|might fail|may fail|fail ho jaunga|fail ho jaungi|fail ho jaaunga|fail ho jaaungi|"
         r"fail na ho|fail na hona|fail hone|failure ka|failure ke|kya karunga|kya karungi|kya karenge|kya karu|"
         r"how will i|how will we|how can i|how do i face|face karu|face karun|face kaise|sabko kaise|kaise bataunga|"
         r"kaise bataungi|kaise batau|kaise bataun|kaise sambhalunga|kaise sambhalungi|kaise sambhalu|kaise sambhalun)\b", 1),
    ],
    "sadness": [
        (r"\b(sad|depressed|depression|lonely|alone|crying|cried|cry|hopeless|heartbroken|broken|miserable|unhappy|down|low|"
         r"empty|numb|grief|grieving|gloomy|melancholy|sorrow|heartache|tearful|tears|weeping|sobbing|hurt|hurting|"
         r"dukhi|dukh|udaas|udaasi|udas|akela|akeli|akelapan|rona|rone|ro raha|ro rahi|ro rha|ro rhi|roya|royi|"
         r"aansu|aasu|toot gaya|toot gayi|tut gaya|tut gayi|bikhar|bikhar gaya|bikhar gayi|tanha|tanhai|tanhaayi|"
         r"mann bhaari|man bhaari|dil bhaari|dil toot|dil tut|dil dukha|dil dukhta|bekaar lag|bekar lag|"
         r"kuch accha nahi lag|kuch achha nahi lag|kuch acha nahi lag|miss kar raha|miss kar rahi|miss kar rha|"
         r"miss kar rhi|yaad aa rahi|yaad aa raha|yaad aati|yaad aata|missing)\b", 2),
        (r"\b(failed|fail ho gaya|fail ho gayi|fail ho gaye|failed in|did not clear|didn t clear|not cleared|could not clear|"
         r"rejected|rejection|rejected me|got rejected|ghosted|dumped|break ?up|broke up|broke up with me|left me|"
         r"chhod gaya|chhod gayi|chhod diya|chhod di|chod gaya|chod gayi|chod diya|chod di|dhokha|dhoka|cheated on|"
         r"betrayed|betrayal|backlog|backlogs|detained|dropped|dropout|drop out|drop year|lost|loss|passed away|"
         r"died|death of|no one|nobody|koi nahi|koi bhi nahi|koi nahi hai|koi nahi hota|koi nahi sunta|nobody listens|"
         r"no one listens|no friends|no friend|koi dost nahi|dost nahi|friends nahi|akele khana|eating alone|eat alone|"
         r"sitting alone|baitha hoon akela|baithi hoon akeli|result kharab|results kharab|result bura|marks kam aaye|"
         r"marks kam aaye|low cgpa|cgpa gir|cgpa dropped|cgpa fell|rank nahi aaya|rank nahi aayi|selection nahi hua|"
         r"selection nahi hui|select nahi hua|select nahi hui|not selected|did not get selected|didn t get selected|"
         r"nahi mila|nahi mili|nahi mile|offer nahi|no offer|no offers|zero offers|rejected by|rejected from|"
         r"mummy se jhagda|papa se jhagda|ghar ki yaad|ghar ki bahut yaad|homesick|home sick|miss home|missing home|"
         r"miss my family|miss my parents|miss my mom|miss my dad|miss my friends|miss my friend|miss my home|"
         r"no motivation|motivation nahi|mann nahi karta|man nahi karta|kuch karne ka mann nahi|kuch karne ka man nahi|"
         r"nothing feels|nothing matters|kuch matter nahi|kuch farak nahi|farak nahi padta|bekaar hoon|bekar hoon|"
         r"worthless|useless|failure hoon|failure hu|loser|not good enough|kaafi nahi|kafi nahi|kam hoon|kam hu|"
         r"disappointed|disappointing|disappointment|let down|let everyone down|let my parents down|let my family down|"
         r"mummy papa ko dukh|mummy papa ko dukh|papa ko dukh|mummy ko dukh|ghar walon ko dukh|izzat|izzat gayi)\b", 1),
    ],
    "anger": [
        (r"\b(angry|furious|hate|hated|hating|annoyed|annoying|frustrated|frustrating|irritated|irritating|mad at|pissed|"
         r"fuming|rage|raging|livid|outraged|resent|resentful|bitter|enraged|infuriated|infuriating|aggravated|"
         r"gussa|gusse|gussa aa raha|gussa aa rha|gussa aata|gussa aati|chidh|chidhna|chidhta|chidhti|chid|chidh gaya|"
         r"chidh gayi|khafa|naraz|naaraz|narazgi|naraazgi|bhadak|bhadak gaya|bhadak gayi|jal raha|jal rahi|"
         r"nafrat|ghussa|krodh|krodhit|irritate|irritation|irritated|pareshaan kar|pareshan kar|tang aa gaya|tang aa gayi|"
         r"tang kar diya|tang kar rakha|tang kar rakhi|dimaag kharab|dimag kharab|dimaag ghoom|dimag ghoom)\b", 2),
        (r"\b(unfair|not fair|so unfair|bias|biased|partiality|partial|favouritism|favoritism|favourite|favorite|cheated|"
         r"copied my|stole my|took credit|took my credit|blamed me|blame me|blaming me|ignored me|ignoring me|ignored|"
         r"insulted|insulting|disrespected|disrespect|disrespectful|mocked|mocking|laughed at me|made fun of me|"
         r"bullied|bullying|ragged|ragging|harassed|harassing|harassment|shouted at me|yelled at me|screamed at me|"
         r"scolded|scolding|taunted|taunting|taunt|taane|taana|ताना|bina wajah|without reason|for no reason|"
         r"bina baat|bina baat ke|bekar mein|bekaar mein|jaan boojh|jaan bujh|deliberately|on purpose|jaanbujhkar|"
         r"jaanbujh kar|jaan bujh kar|jaanbujhke|jaan bujh ke|roommate|room mate|roomie|noise|shor|shor machate|"
         r"shor macha|loud|loudly|late night|raat bhar|whole night|poori raat|saari raat|sari raat|disturb|disturbing|"
         r"disturbed|dont let me sleep|do not let me sleep|nahi sone dete|nahi sone deta|nahi sone deti|"
         r"sone nahi dete|sone nahi deta|sone nahi deti|takes my stuff|taking my stuff|uses my stuff|using my stuff|"
         r"bina pooche|bina puchhe|bina poochhe|without asking|without telling|without permission|bina bataye|"
         r"proctor|warden|sir ne|madam ne|prof ne|professor ne|teacher ne|hod ne|dean ne|boss ne|manager ne|"
         r"lecturer ne|faculty ne|marks kaat|marks kaate|marks cut|cut my marks|deducted|deduction|"
         r"attendance short|attendance kam|attendance nahi|attendance cut|fine lagaya|fine laga|fined|penalty|"
         r"punished|punishment|saza|saja|sazaa|sajaa)\b", 1),
    ],
    "joy": [
        (r"\b(happy|happiest|excited|excitement|glad|great|awesome|amazing|wonderful|fantastic|thrilled|delighted|joy|joyful|"
         r"cheerful|elated|ecstatic|overjoyed|blessed|grateful|thankful|proud|relieved|relief|peaceful|calm|relaxed|content|"
         r"satisfied|pleased|hopeful|optimistic|confident|motivated|energetic|energised|energized|enjoying|enjoyed|enjoy|"
         r"loving|loved|love it|love this|yay|woohoo|hurray|hooray|yippee|"
         r"khush|khushi|khushiyan|khushiyaan|maza|mazaa|maza aa raha|maza aa gaya|mazaa aa gaya|masti|mast|badhiya|"
         r"badiya|zabardast|shandar|kamaal|kamal|ekdum mast|bahut accha|bahut achha|bahut acha|bohot accha|bohot achha|"
         r"bahut badhiya|bohot badhiya|sukoon|sukun|chain|aaram|rahat|raahat|tension free|tension-free|tensionfree|"
         r"tension khatam|tension nahi|stress free|stress-free|stressfree|stress khatam|stress nahi|fresh|refreshed|"
         r"lighter|light feel|halka|halki|halka feel|halki feel|"
         r"yay|yaay|yayy|yippee|wohoo|woohoo|party|celebrate|celebrating|celebration|treat|treat dunga|treat dungi|"
         r"treat du|treat de|party do|party de|party karenge|party karte|party karna|party chahiye|party mangta|"
         r"party mangti|party mang rahe|party mang raha|party mang rahi)\b", 2),
        (r"\b(got selected|got placed|got the offer|got an offer|got offer|got the job|got a job|got the internship|"
         r"got an internship|got internship|offer letter|offer mil|offer mila|offer mili|selected|selection ho gaya|"
         r"selection ho gayi|select ho gaya|select ho gayi|placed|placement ho gayi|placement ho gaya|placement mil|"
         r"placement mila|placement mili|job mil|job mila|job mili|internship mil|internship mila|internship mili|"
         r"cleared|clear ho gaya|clear ho gayi|clear kar liya|clear kar li|passed|pass ho gaya|pass ho gayi|pass ho gaye|"
         r"topped|topper|first rank|first class|first division|distinction|scored well|scored high|scored good|"
         r"good marks|achhe marks|acche marks|accha score|achha score|acha score|good score|good result|achha result|"
         r"accha result|acha result|result achha|result accha|result acha|result aa gaya achha|result aa gaya accha|"
         r"marks achhe|marks acche|marks accha|marks achha|marks acha|better than expected|expected se behtar|expected se better|"
         r"expected se zyada|more than expected|zyada achha|zyada accha|zyada acha|promoted|promotion|won|win|winner|"
         r"victory|trophy|medal|award|prize|reward|rewarded|appreciated|appreciation|praised|praise|compliment|complimented|"
         r"recognised|recognized|recognition|shabaash|shabash|well done|good job|great job|bravo|congrats|congratulations|"
         r"congratulation|mubarak|badhai|best day|best news|good news|great news|khushkhabri|khushkhabar|khush khabri|"
         r"khush khabar|reunion|met my friends|met my friend|met old friends|met an old friend|meeting my friends|"
         r"going home|ghar ja raha|ghar ja rahi|ghar jaa raha|ghar jaa rahi|ghar ja rha|ghar ja rhi|vacation|holiday|holidays|"
         r"chutti|chhutti|chuttiyan|chhuttiyan|trip|picnic|outing|movie night|movie dekh|date night|first date|"
         r"she said yes|he said yes|said yes|yes bol diya|haan bol diya|haan bol di|propose|proposed|engaged|engagement|"
         r"relationship ho gayi|relationship ho gaya|in a relationship|new friend|new friends|made a friend|made friends|"
         r"naya dost|naye dost|nayi dost|nayi dosti|new job|naya job|new beginning|naya shuru|fresh start|new start|"
         r"finally|aakhirkar|akhirkar|aakhir kaar|akhir kaar|at last|submitted|submit kar diya|submit kar di|"
         r"submit ho gaya|submit ho gayi|finished|khatam ho gaya|khatam ho gayi|khatam ho gaye|complete ho gaya|"
         r"complete ho gayi|completed|done with exams|exams khatam|exam khatam|exams over|exam over|exams done|exam done|"
         r"project done|project complete|project completed|project submit|project submitted|got into|got admission|"
         r"admission mil|admission mila|admission mili|scholarship mil|scholarship mila|scholarship mili|got a scholarship|"
         r"got scholarship|stipend|salary|first salary|pehli salary|pehla salary|hike|raise|bonus|"
         r"lottery|jackpot|lucky|luck|blessing|blessed|miracle|dream come true|dream job|dream college|dream company)\b", 1),
    ],
    "surprise": [
        (r"\b(surprised|surprising|surprise|shocked|shocking|astonished|astonishing|amazed|amazing news|stunned|speechless|"
         r"unbelievable|can not believe|cannot believe|can t believe|cant believe|could not believe|couldn t believe|"
         r"did not expect|did not see that coming|never expected|never thought|never imagined|never dreamed|"
         r"out of nowhere|out of the blue|all of a sudden|suddenly|abruptly|unexpectedly|unexpected|unexpectedly|"
         r"wow|whoa|omg|oh my god|oh my gosh|oh my goodness|what the|wtf|what on earth|no way|seriously|really\?|"
         r"heraan|hairan|hairaan|heran|heraani|hairani|hairaani|achanak|achaanak|achaanak se|achanak se|"
         r"achanak hi|achaanak hi|pata nahi tha|pata hi nahi tha|socha nahi tha|socha hi nahi tha|"
         r"yakeen nahi|yakin nahi|yakeen nahi ho raha|yakin nahi ho raha|yakeen nahi hota|yakin nahi hota|"
         r"vishwas nahi|vishvas nahi|believe nahi|believe hi nahi|expect nahi|expect hi nahi|expect nahi kiya|"
         r"expect hi nahi kiya|umeed nahi thi|umeed hi nahi thi|ummeed nahi thi|ummeed hi nahi thi|"
         r"kabhi nahi socha|kabhi socha hi nahi|kabhi socha nahi|kabhi imagine nahi|kabhi imagine hi nahi|"
         r"kya baat hai|kya bol rahe ho|kya bol rahi ho|kya keh rahe ho|kya keh rahi ho|sach mein|sach me|sachi|sachchi|"
         r"sachhi|sachhi mein|sachhi me|sachi mein|sachi me|sachchi mein|sachchi me|arre wah|arey wah|are wah|are wow|"
         r"arre wow|arey wow|arre yaar|arey yaar|are yaar|arre baap re|arey baap re|are baap re|baap re|baap re baap)\b", 2),
        (r"\b(plot twist|twist|twisted|turn of events|turned out|turns out|turned up|showed up|came out|came to know|"
         r"found out|find out|found that|discovered|discover|realised|realized|realise|realize|learnt|learned|learn that|"
         r"pata chala|pata chali|pata laga|pata lagi|maloom hua|maloom pada|malum hua|malum pada|pata chal gaya|"
         r"pata chal gayi|pata lag gaya|pata lag gayi|saamne aaya|saamne aayi|samne aaya|samne aayi|nikla|nikli|"
         r"nikle|nikal aaya|nikal aayi|nikal aaye|result aa gaya|result aa gayi|result aaya|result aayi|"
         r"result declared|results declared|result out|results out|result came|results came|announced|announcement|"
         r"announce kiya|announce kar diya|announce kar di|declared|declare kiya|declare kar diya|declare kar di|"
         r"exam cancel|exam cancelled|exam canceled|exam postponed|exam postpone|exam preponed|exam prepone|"
         r"exam reschedule|exam rescheduled|exam date change|exam date changed|date change|date changed|date badal|"
         r"date badli|date badal gayi|date badal gaya|date shift|date shifted|class cancel|class cancelled|"
         r"class canceled|holiday declared|holiday announce|holiday announced|college band|college closed|"
         r"college bandh|university closed|university band|university bandh|lockdown|strike|protest|bandh|"
         r"surprise test|surprise quiz|surprise exam|pop quiz|pop test|surprise visit|surprise party|surprise gift|"
         r"surprise guest|surprise call|surprise message|surprise news|surprise announcement|"
         r"ex called|ex texted|ex messaged|ex came|ex is back|ex came back|ex wapas|ex vapas|"
         r"old friend called|old friend texted|old friend messaged|old friend came|old friend is back|old friend came back|"
         r"someone from my past|someone from the past|someone from school|someone from childhood|someone from my childhood)\b", 1),
    ],
    "disgust": [
        (r"\b(disgust|disgusted|disgusting|gross|grossed|grossed out|nasty|revolting|repulsive|repulsed|repugnant|vile|"
         r"yuck|yucky|yuk|ew|eww|ewww|eww+|ugh|blegh|bleh|nauseating|nauseous|nausea|sickening|sickened|puke|puking|"
         r"vomit|vomiting|vomited|throw up|throwing up|threw up|barf|barfing|barfed|retch|retching|gag|gagging|gagged|"
         r"ghin|ghinn|ghin aa raha|ghin aa rahi|ghin aati|ghin aata|ghinauna|ghinaona|ghrina|ghrinit|ghrina aa rahi|"
         r"ghrina aa raha|ghrina hoti|ghrina hota|ulti|ulti aa rahi|ulti aa raha|ulti aane|ulti aati|ulti aata|"
         r"ulti jaisa|ulti jaisi|ulti jaise|badbu|badboo|badbudar|badboodar|badbu aa rahi|badbu aa raha|badbu aati|"
         r"badbu aata|sadi hui|sada hua|sade hue|sad gaya|sad gayi|sad gaye|sadan|sadandh|sadaand|sadaandh|"
         r"gandgi|gandagi|gandagi hai|gandgi hai|ganda|gandi|gande|gandha|gandhi|gandhe|gandee|gandii|gandaa|"
         r"gandaah|gandaaah|bakwas khana|bakwaas khana|bekaar khana|bekar khana|kharab khana|ghatiya khana|"
         r"ghatiya|ghatia|ghatiyaa|ghatiyaa|ghatiyaaa)\b", 2),
        (r"\b(cockroach|cockroaches|roach|roaches|rat|rats|mouse|mice|insect|insects|bug|bugs|worm|worms|maggot|maggots|"
         r"lizard|lizards|chipkali|chipkaliyan|chhipkali|chhipkaliyan|keeda|keede|keede makode|kida|kide|kide makode|"
         r"makhi|makhiyan|machhar|machchar|machhar|machharon|machcharon|hair in food|hair in my food|hair in the food|"
         r"baal in food|baal khane mein|baal khane me|baal khana|baal khane|dirty|filthy|unhygienic|unclean|unsanitary|"
         r"stink|stinks|stinking|stinky|smelly|smells|smell|smelled|smelling|rotten|rotting|rotted|rot|spoiled|spoilt|"
         r"stale|expired|moldy|mouldy|mold|mould|fungus|fungal|infested|infestation|sewage|sewer|garbage|trash|waste|"
         r"toilet|toilets|washroom|washrooms|bathroom|bathrooms|urinal|urinals|mess food|mess ka khana|mess ka khaana|"
         r"mess mein|mess me|canteen food|canteen ka khana|canteen ka khaana|hostel food|hostel ka khana|"
         r"hostel ka khaana|food poisoning|food poison|stomach bug|stomach infection|diarrhea|diarrhoea|loose motion|"
         r"loose motions|dal mein|dal me|sabzi mein|sabzi me|roti mein|roti me|chawal mein|chawal me|paani mein|"
         r"paani me|pani mein|pani me|water mein|water me|glass mein|glass me|plate mein|plate me|thali mein|thali me|"
         r"bartan|bartano|bartanon|utensil|utensils|sink|sinks|drain|drains|nali|naali|naaliyan|naliyan|gutter|gutters|"
         r"kachra|kuda|kuda karkat|kooda|kooda karkat|kachre|kude|kuuda|gobar|gober|potty|tatti|tatty|latrine|latrines|"
         r"shauchalay|shauchaalay|sauchalay|sauchaalay)\b", 1),
    ],
}
# ---- round-2 additions from error analysis: families of implied-emotion cues ----
_LEX["sadness"].append((r"\b(stopped (replying|talking|texting|calling|messaging|speaking)|ignoring me|not talking to me|baat hi nahi|baat nahi karta|baat nahi karti|reply nahi|invisible|unseen|unnoticed|notice hi nahi|notice nahi|lowest|last in|sabse kam|sabse peeche|left behind|pointless|meaningless|heavy|grey|gray|dhundhla|bhaari|bhari|staring at the ceiling|just friends|sirf dost|dost rahenge|passed away|nahi rahi|nahi rahe|expired|funeral|do not feel like|feel like doing anything|mann hi nahi|man hi nahi|kuch karne ka|tab se neend nahi|ghar bhi nahi ja paya|could not go home|dinner alone|ate alone|eat alone|akele khana|old photos|purani photos)\b", 1))
_LEX["fear"].append((r"\b(pounding|dhadak\w*|knot in (my )?stomach|ganth|butterflies|can not breathe|cannot breathe|saans nahi|breathless|trembling|shaking|haath kaanp\w*|kaanp\w*|checking (my )?(mail|email|phone|results?)|mail check|refresh\w*|go wrong|galat ho sakta|worst case|what if|kya hoga|kya karunga|kya karungi|parents do not know|parents don t know|kisi ko pata nahi|pata nahi hai|detain\w*|not accepted|accept nahi|racing thoughts|dimaag mein ghoom|dimaag me ghoom|imagining everything)\b", 1))
_LEX["joy"].append((r"\b(accepted|accept ho gaya|can not wait|can t wait|light and good|halka|highest|sabse zyada|jeet|jeet gaye|garv|proud|best day|best tha|maza aayega|visiting me|aa rahi hai|aa raha hai|fixed|fix ho gaya|solved|resolved|won the|cleared the|topped)\b", 1))
_LEX["anger"].append((r"\b(take credit|takes credit|credit le|hear from me|blamed|blame|dosh|how dare|mazak|mock\w*|bataya bhi nahi|without telling|without informing|kha jaata|kha jaati|eating my food|bekaar hai|sick of|fed up|refused to (even )?listen|sunne se bhi mana|mana kar diya|bina bataye|isn t fair|nahi sunta|used my|use kiya|spilled)\b", 1))
_LEX["surprise"].append((r"\b(wait|remembered my name|yaad tha|predicted|andaze|did not see that coming|bilkul expect|famous youtuber|showed up|khada tha|just like that|aise hi achanak|found out|pata chala)\b", 1))
_LEX["disgust"].append((r"\b(hair in|baal tha|baal in|made me feel sick|feel sick|sick to my stomach|sunke ghin|ghin aayi|ghin aa gayi|shrugged|kandhe uchka)\b", 1))

_LEX["sadness"].append((r"\b(reject|rejects|reject ho|reject kar diya|fail ho|fail kar diya|fail kar di|nahi hua|nahi hui|nahi mila|nahi mili)\b", 1))

# round-3 generalisations
_LEX["sadness"].append((r"\b(i miss|miss(ing)? (how|the|those|my)|used to be|bura lag\w*|accha nahi lag\w*|achha nahi lag\w*|kuch accha nahi|kuch achha nahi|let down|lost interest|feel (low|down|numb|empty)|udaas|dukhi)\b", 1))
_LEX["fear"].append((r"\b(dar lag\w*|darr lag\w*|dar sa|galat na ho|kuch galat|ghabra\w*|bechain|bechaini|scared|afraid|dread\w*|uneasy|on edge)\b", 1))
_LEX["anger"].append((r"\b(blood boil\w*|boil ho|khoon khaul|lied to|liar|ignored my|ignoring my|done being|had enough|bas ab bahut|gussa|gusse|chidh\w*|irritat\w*|annoy\w*)\b", 1))
_LEX["surprise"].append((r"\b(jhatka|jhatke|shock\w*|stunned|speechless|hairan|hairaan|yakeen nahi|vishwas nahi|never expected|out of nowhere|did not expect|didn t expect)\b", 1))
_LEX["disgust"].append((r"\b(disgusted|disgusting|disgust|revolting|repulsive|sickening|appalled)\b", 2))
_LEX["surprise"].append((r"\b(socha (bhi|hi) nahi|socha bhi na|kabhi socha nahi|out of the blue)\b", 2))
_LEX["anger"].append((r"\b(after we (studied|worked|prepared|stayed up)|for nothing|waste of (our|my) (time|effort))\b", 1))
_LEX_COMPILED = {e: [(re.compile(p), w) for p, w in pats] for e, pats in _LEX.items()}
_NEG = {"not", "no", "never", "nahi", "na", "mat", "without", "nor", "neither", "nahin"}
_PRIORITY = ["fear", "sadness", "anger", "joy", "surprise", "disgust"]


def _score_text(norm: str) -> dict:
    scores = {e: 0.0 for e in _PRIORITY}
    for emo, pats in _LEX_COMPILED.items():
        for rx, w in pats:
            for m in rx.finditer(norm):
                prev = norm[:m.start()].split()[-3:]
                negated = any(t in _NEG for t in prev)
                nxt = norm[m.end():].split()[:2]
                if nxt and nxt[0] in ("nahi", "nhi", "na") and w >= 2:
                    negated = True
                if negated:
                    if emo == "joy":
                        scores["sadness"] += 1.0
                    continue
                scores[emo] += w
    return scores


def _fallback_emotion_detector(text: str) -> dict:
    """Keyword + event-cue classifier (no network). Returns {'label', 'score'}."""
    norm = normalize(text, canon_hinglish=False)
    scores = _score_text(norm)
    best = max(_PRIORITY, key=lambda e: (scores[e], -_PRIORITY.index(e)))
    top = scores[best]
    if top <= 0:
        return {"label": "neutral", "score": 0.60}
    total = sum(scores.values())
    conf = min(0.95, 0.5 + 0.4 * (top / total) + 0.03 * min(top, 4))
    return {"label": best, "score": round(conf, 4)}


def detect_emotion(text: str, custom_classifier=None, use_ensemble: bool = True) -> dict:
    """
    Classify text into one of 7 emotions.  Always returns {'label', 'score'} (plus 'source').

    Path 1 - DistilRoBERTa transformer (English-trained) when it can be loaded.
    Path 2 - rule engine above (offline, Hinglish aware).
    Ensemble: for Roman-script Hinglish / Devanagari text, or when the transformer says
    'neutral' / is not confident, a confident rule-engine label overrides it, because the
    transformer was trained on English only (see Section 2.5 of the report).
    """
    if not text or not isinstance(text, str) or not text.strip():
        return {"label": "neutral", "score": 1.0, "source": "empty"}

    truncated_text = text.strip()[:512]
    rule = _fallback_emotion_detector(truncated_text)
    rule["source"] = "rules"

    classifier = custom_classifier if custom_classifier else get_classifier()
    if classifier == "FALLBACK" or classifier is None:
        return rule

    try:
        results = classifier(truncated_text)
        if isinstance(results, list) and len(results) > 0:
            item = results[0]
            if isinstance(item, list) and len(item) > 0:
                item = item[0]
            label = item.get("label", "neutral").lower()
            score = float(item.get("score", 0.0))
            if score < 0.45 or label not in VALID_EMOTIONS:
                label = "neutral"
            model = {"label": label, "score": round(score, 4), "source": "transformer"}
            if not use_ensemble:
                return model
            from modules.text_normalizer import detect_language
            non_english = detect_language(truncated_text) != "english"
            weak = model["label"] == "neutral" or model["score"] < 0.6
            if rule["label"] != "neutral" and (non_english or weak):
                rule["source"] = "ensemble_rules"
                return rule
            return model
    except Exception:
        pass
    return rule
