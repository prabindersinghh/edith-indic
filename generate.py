"""Generates EDITH-Tiny's training data from code (schema-first, like AeroSLM).

Every example is a spoken-style request -> one exact JSON action. v2 builds requests from
parts (topic patterns x places x products, activities x people, many phrasings per action,
English and Hinglish) instead of fixed lists, then roughs them up the way speech recognition
does: wake-word mishears, fillers, homophones ("two" for "to", "male" for "mail"), dropped
punctuation, odd casing.

    python generate.py --n 60000 --out data
writes data/train.jsonl, data/val.jsonl, data/test.jsonl  ({"prompt", "completion"})

EarBench (earbench/items.py) was written and frozen before this file, and none of its
sentences are produced here; it is the honest test of whether the variety generalises.
"""
import argparse
import json
import os
import random

from schema import prompt

try:   # decontamination: never train on a sentence that is in the benchmark
    from earbench.items import ITEMS as _BENCH
    BENCH = {" ".join(u.lower().strip(" .?").split()) for u, *_ in _BENCH}
except Exception:
    BENCH = set()

R = random.Random(7)
C = R.choice

# ---------------------------------------------------------------- vocabulary

NAMES = ["rahul", "priya", "aman", "simran", "karan", "neha", "arjun", "riya", "vikram", "ananya",
         "rohit", "sneha", "mike", "sarah", "john", "emma", "david", "lisa", "harpreet", "gurpreet",
         "manpreet", "jaspreet", "ravi", "pooja", "sahil", "tanya", "ishaan", "kavya", "aditya", "diya",
         "yuvraj", "navneet", "sukhman", "anjali", "varun", "nikhil", "zoya", "farhan", "alex", "chris",
         "maria", "daniel", "sofia", "tom", "rachel", "omar", "ayesha", "deepak", "sunita", "rajesh",
         "taran", "baljit", "mehak", "noor", "akash", "shreya", "vivek", "tanvi", "kunal", "ritika"]
RELATIONS = ["dad", "mom", "my manager", "the client", "my professor", "my team", "my sister",
             "my brother", "my mentor", "the recruiter", "my cofounder", "the accountant", "my wife",
             "my husband", "my roommate", "the vendor", "hr", "support", "the principal", "my coach"]
DOMAINS = ["gmail.com", "outlook.com", "company.com", "yahoo.com", "icloud.com", "proton.me"]


# ---------------------------------------------------------------- open vocabulary (v3)
# v2 failed on names and topics it never saw ("kabir" -> "ir"): it had memorised fixed lists.
# v3 mixes in made-up names and random real words, so the only way to get them right is to
# copy them from the request. Names used in EarBench are excluded on purpose.
SYL_A = ["ka", "ma", "ra", "sa", "ta", "na", "pa", "ja", "da", "ha", "va", "ba", "ga", "la", "ri", "mi",
         "ni", "si", "di", "vi", "an", "ar", "ish", "ad", "om", "ru", "lo", "ze", "ty", "ko", "bo", "el"]
SYL_B = ["an", "ir", "ra", "na", "ya", "sh", "il", "ek", "it", "un", "av", "ika", "esh", "ina", "deep",
         "preet", "jot", "veer", "leen", "ton", "son", "ley", "mon", "dra", "nav", "kar", "lyn", "ria"]
BENCH_NAMES = {"kabir", "meera", "jatin", "sharma"}


def made_up_name():
    while True:
        n = C(SYL_A) + C(SYL_B) + (C(SYL_B) if R.random() < 0.25 else "")
        if 3 <= len(n) <= 9 and n not in BENCH_NAMES:
            return n


try:   # a big list of real English words when available (pip install wordfreq)
    from wordfreq import top_n_list
    _STOP = set("the of and to a in is it you that he was for on are with as i his they be at one have this from or had by "
                "not word but what some we can out other were all there when up use your how said an each she which do their "
                "time if will way about many then them write would like so these her long make thing see him two has look "
                "more day could go come did number sound no most people my over know water than call first who may down side "
                "been now find any new work part take get place made live where after back little only round man year came "
                "show every good me give our under name very through just form sentence great think say help low line differ "
                "turn cause much mean before move right boy old too same tell does set three want air well also play small end "
                "put home read hand port large spell add even land here must big high such follow act why ask men change went "
                "light kind off need house picture try us again animal point mother world near build self earth father".split())
    WORDS = [w for w in top_n_list("en", 25000) if w.isalpha() and len(w) >= 4 and w not in _STOP][:15000]
except Exception:
    WORDS = []


def open_topic():
    """Two or three random real words: a topic no template has ever seen."""
    if not WORDS:
        return None
    return " ".join(C(WORDS) for _ in range(C([1, 2, 2, 3])))


def person():
    r = R.random()
    if r < 0.45:
        return C(NAMES)
    if r < 0.7:
        return made_up_name()
    if r < 0.8:
        return f"{made_up_name()} {C(['ji', 'sir', 'madam', 'bhai', ''])}".strip()
    return C(RELATIONS)


CITIES = ["mohali", "chandigarh", "delhi", "mumbai", "bangalore", "pune", "hyderabad", "jaipur",
          "ludhiana", "patiala", "kolkata", "chennai", "goa", "shimla", "london", "toronto", "new york",
          "singapore", "sydney", "tokyo", "paris", "san francisco", "dubai", "lahore", "kathmandu"]
PRODUCTS = ["iphone 17", "galaxy s26", "pixel 10", "airpods pro 3", "ps5", "macbook pro", "kindle",
            "apple watch", "ipad air", "oneplus 14", "nothing phone 3", "steam deck", "dyson v15",
            "sony wh-1000xm6", "royal enfield classic 350", "tesla model y", "mahindra thar", "rtx 5090"]
TEAMS = ["india", "australia", "pakistan", "england", "mumbai indians", "chennai super kings",
         "punjab kings", "real madrid", "barcelona", "manchester united", "the lakers", "argentina"]
ENTITIES = ["openai", "anthropic", "nvidia", "tesla", "isro", "nasa", "apple", "google", "meta",
            "microsoft", "reliance", "tata motors", "spacex", "the rbi", "zomato", "infosys"]
HOWTO = ["make masala chai", "tie a tie", "change a car tyre", "learn python fast", "fix a slow laptop",
         "improve my sleep", "start a podcast", "file income tax", "clean airpods", "renew a passport",
         "cook rajma", "do a plank properly", "write a cover letter", "set up a vpn", "grow tomatoes"]
THINGS_NEAR = ["coffee shop", "atm", "petrol pump", "hospital", "gym", "pharmacy", "barber",
               "metro station", "bookstore", "dhaba", "ev charging station", "post office"]
FACTS = ["speed of light", "population of india", "height of mount everest", "boiling point of water",
         "distance to the moon", "capital of brazil", "longest river in the world", "inventor of the telephone"]
COINS = ["bitcoin", "ethereum", "solana", "dogecoin"]


def search_pair():
    """(spoken topic, clean query). Built from patterns so the model learns the shape."""
    city, city2 = C(CITIES), C(CITIES)
    p, t, e, h, x = C(PRODUCTS), C(TEAMS), C(ENTITIES), C(HOWTO), C(THINGS_NEAR)
    pairs = [
        (f"weather in {city}", f"weather in {city}"), (f"weather in {city} tomorrow", f"weather in {city} tomorrow"),
        (f"is it going to rain in {city}", f"rain in {city}"), (f"price of the {p}", f"{p} price"),
        (f"{p} reviews", f"{p} reviews"), (f"{t} match score", f"{t} match score"),
        (f"latest news about {e}", f"news about {e}"), (f"how to {h}", f"how to {h}"),
        (f"nearest {x}", f"nearest {x}"), (f"{x} near me", f"{x} near me"),
        (f"flights from {city} to {city2}", f"flights {city} to {city2}"),
        (f"train from {city} to {city2}", f"train {city} to {city2}"),
        (f"how far is {city2} from {city}", f"distance {city} to {city2}"), (f"time in {city}", f"time in {city}"),
        (f"{C(COINS)} price", None), (C(FACTS), None), (f"best restaurants in {city}", f"best restaurants in {city}"),
        (f"who is the ceo of {e}", f"ceo of {e}"), (f"{e} share price", f"{e} share price"),
        (f"things to do in {city}", f"things to do in {city}"), (f"is the {p} worth buying", f"{p} worth buying"),
        (f"{p} vs {C(PRODUCTS)}", None), (f"when does {t} play next", f"{t} next match"),
    ]
    s, q = C(pairs)
    return s, (q or s)


HINGLISH_SEARCH = [
    ("{c} mein aaj mausam kaisa hai", "weather in {c} today"), ("kal {c} mein barish hogi kya", "rain in {c} tomorrow"),
    ("{p} ka price kitna hai", "{p} price"), ("{p} ki review batao", "{p} reviews"),
    ("{t} ka score kya hai", "{t} match score"), ("{e} ki latest news kya hai", "news about {e}"),
    ("{c} se {c2} ki train kab hai", "train {c} to {c2}"), ("{c} mein best khana kahan milega", "best restaurants in {c}"),
    ("sabse paas {x} kahan hai", "nearest {x}"), ("{h} kaise karte hain", "how to {h}"),
    ("dollar ka rate kitna hai", "usd to inr rate"), ("sone ka bhav kya hai aaj", "gold rate today"),
    ("{k} ka rate kya chal raha hai", "{k} price"), ("aaj ki taaza khabar sunao", "today's news"),
]


def hinglish_search():
    s, q = C(HINGLISH_SEARCH)
    v = dict(c=C(CITIES), c2=C(CITIES), p=C(PRODUCTS), t=C(TEAMS), e=C(ENTITIES), x=C(THINGS_NEAR),
             h=C(HOWTO), k=C(COINS))
    return s.format(**v), q.format(**v)


ACTIVITIES = ["meeting", "call", "lunch", "dinner", "coffee", "catch up", "review", "sync", "1 on 1",
              "interview", "standup", "demo", "workshop", "brainstorm", "pitch", "study session",
              "doctor appointment", "dentist", "gym", "yoga", "football practice", "guitar class",
              "flight", "movie", "haircut", "car service", "team outing", "hackathon submission",
              "office hours", "parent teacher meeting", "date night", "birthday party", "webinar",
              "code review", "board meeting", "site visit", "therapy session", "swimming", "lab"]
SOLO = {"doctor appointment", "dentist", "gym", "yoga", "flight", "haircut", "car service", "swimming",
        "standup", "webinar", "lab", "office hours", "study session", "hackathon submission", "code review"}


def event_title():
    a = C(ACTIVITIES)
    if a not in SOLO and R.random() < 0.6:
        return f"{a} with {person()}"
    if R.random() < 0.15:
        return f"{C(['project', 'product', 'marketing', 'q3', 'design', 'sales'])} {a}"
    if R.random() < 0.2 and WORDS:
        return f"{C(WORDS)} {a}"
    return a


REMIND_VERBS = [("call {p}", "{p} ko call karna hai"), ("text {p}", "{p} ko message karna hai"),
                ("reply to {p}", "{p} ko reply karna hai"), ("email {p} the report", None),
                ("pick up {p}", "{p} ko pick karna hai"), ("wish {p} happy birthday", "{p} ko birthday wish karna hai"),
                ("pay the {b} bill", "{b} ka bill bharna hai"), ("buy {g}", "{g} lana hai"),
                ("take my {m}", "{m} leni hai"), ("submit the {w}", "{w} submit karna hai"),
                ("book {t} tickets", "{t} ki ticket book karni hai"), ("charge my {d}", "{d} charge karna hai"),
                ("water the plants", "paudhon ko paani dena hai"), ("drink water", "paani peena hai"),
                ("go for a walk", "walk pe jaana hai"), ("push the code", "code push karna hai"),
                ("renew the {r}", "{r} renew karna hai"), ("cancel the {s} subscription", "{s} ka subscription cancel karna hai"),
                ("back up my laptop", "laptop ka backup lena hai"), ("check the oven", "oven check karna hai"),
                ("lock the door", "darwaza band karna hai"), ("start the washing machine", "washing machine chalani hai")]
FILL = dict(b=["electricity", "phone", "internet", "credit card", "water", "gas"],
            g=["milk", "eggs", "bread", "vegetables", "a birthday gift", "batteries", "coffee"],
            m=["medicine", "vitamins", "tablets"], w=["assignment", "report", "timesheet", "expense claim", "form"],
            t=["train", "flight", "movie", "bus", "concert"], d=["phone", "airpods", "laptop", "watch"],
            r=["domain", "insurance", "gym membership", "library card"], s=["netflix", "spotify", "prime", "icloud"])


def remind_title(hinglish=False):
    en, hi = C(REMIND_VERBS)
    v = {k: C(vals) for k, vals in FILL.items()}
    if WORDS and R.random() < 0.3:
        v["g"] = C(WORDS)
    v["p"] = person()
    if hinglish and hi:
        return hi.format(**v)
    return en.format(**v)


MEMORY_Q = [("what did {n} say about the {x}", "{n} {x}"), ("what was the {x} we discussed", "{x}"),
            ("what did we decide about the {x}", "{x} decision"), ("remind me what {n} told me about the {x}", "{n} {x}"),
            ("what was that {y} {n} mentioned", "{n} {y}"), ("what did i say about the {x} earlier", "{x}"),
            ("summarise my last conversation", "conversation"), ("what happened in the last meeting", "meeting"),
            ("what did {n} ask me to do", "{n} request"), ("what number did {n} give me", "{n} number"),
            ("{n} ne {x} ke baare mein kya kaha tha", "{n} {x}"), ("{x} pe kya decide hua tha", "{x} decision"),
            ("pichli baat mein kya hua tha", "conversation")]
MEM_X = ["deadline", "budget", "price", "launch", "contract", "salary", "trip", "venue", "plan", "invoice",
         "roadmap", "hiring", "exam", "rent", "party"]
MEM_Y = ["restaurant", "book", "movie", "app", "shop", "place", "website", "course"]
DRIVE_Q = ["resume", "pitch deck", "battery paper", "invoice", "project proposal", "budget sheet",
           "notes from class", "contract", "research paper", "offer letter", "id card", "bank statement",
           "lease", "thesis draft", "design mockups", "meeting notes", "expense sheet", "certificate",
           "portfolio", "marketing plan", "photos from the trip", "insurance papers", "syllabus", "visa form"]
CHAT = ["how are you", "tell me a joke", "what can you do", "thank you", "who are you", "good morning",
        "i'm feeling tired", "explain recursion simply", "what is 25 times 4", "motivate me", "you're awesome",
        "kaise ho", "kya haal hai", "ek joke sunao", "what should i name my startup",
        "give me a quick tip for public speaking", "translate hello to punjabi", "what does api stand for",
        "say something funny", "help me think through a decision", "write a two line poem", "shukriya",
        "okay cool", "i had a long day", "what's 15 percent of 240", "how do you spell necessary",
        "i'm bored", "tell me a fun fact", "good night", "that was helpful", "what's the meaning of serendipity",
        "should i take a break", "how many days in a leap year", "mood off hai yaar", "kuch accha bolo",
        "tum kaun ho", "what's your favourite colour", "give me a riddle", "i love you edith", "nice",
        "explain gravity like i'm five", "what's a good habit to start", "convert 5 miles to km",
        "bahut badhiya", "i'm stressed about exams", "say hi to my friend", "roast me a little"]

# ---------------------------------------------------------------- time handling

DAYS = [("today", "today"), ("tomorrow", "tomorrow"), ("day after tomorrow", "day_after"),
        ("aaj", "today"), ("kal", "tomorrow"), ("parso", "day_after"), ("tonight", "today"),
        ("this evening", "today"), ("tomorrow morning", "tomorrow"), ("kal subah", "tomorrow")]
WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]


def spoken_time(lo=6, hi=23):
    """A time as people say it, and its 24h form."""
    h = R.randint(lo, hi)
    m = C([0, 0, 0, 15, 30, 45, 10, 20, 40, 50, 5])
    h12 = h % 12 or 12
    ampm = "am" if h < 12 else "pm"
    style = R.random()
    if style < 0.25:
        s = f"{h12} {ampm}" if m == 0 else f"{h12}:{m:02d} {ampm}"
    elif style < 0.35:
        s = f"{h12} {m:02d} {ampm}" if m else f"{h12} {ampm}"            # ASR: "6 30 pm"
    elif style < 0.45:
        s = f"{h12}{ampm}" if m == 0 else f"{h12}.{m:02d} {ampm}"
    elif style < 0.55 and m == 0:
        s = (f"{h12} in the morning" if h < 12 else f"{h12} in the afternoon" if h < 17
             else f"{h12} in the evening" if h < 21 else f"{h12} at night")
    elif style < 0.75:
        part = "subah" if h < 12 else "dopahar" if h < 16 else "shaam" if h < 20 else "raat"
        s = f"{part} {h12} baje" if m == 0 else (f"{part} saade {h12} baje" if m == 30 else f"{part} {h12}:{m:02d} baje")
    elif style < 0.85 and m in (0, 30, 15, 45):
        s = {0: f"{h12} o'clock {ampm}", 30: f"half past {h12} {ampm}", 15: f"quarter past {h12} {ampm}",
             45: f"quarter to {(h + 1) % 12 or 12} {('am' if (h + 1) % 24 < 12 else 'pm')}"}[m]
    elif h >= 13 and R.random() < 0.5:
        s = f"{h}:{m:02d}"                                                   # 24h said directly
    else:
        s = f"{h12}:{m:02d} {ampm}"
    return s, f"{h:02d}:{m:02d}"


def time_for(day_phrase):
    """Keep the time consistent with words like 'tonight' or 'tomorrow morning'."""
    if any(w in day_phrase for w in ("tonight", "evening")):
        return spoken_time(17, 23)
    if any(w in day_phrase for w in ("morning", "subah")):
        return spoken_time(6, 11)
    return spoken_time()


def spoken_day():
    if R.random() < 0.28:
        d = C(WEEKDAYS)
        return C([f"on {d}", d, f"this {d}", f"{d} ko", f"next {d}", f"coming {d}"]), d
    return C(DAYS)


def duration():
    mins = C([15, 20, 30, 30, 45, 60, 60, 90, 120, 180])
    if mins < 60:
        s = C([f"for {mins} minutes", f"{mins} min", f"{mins} minute ka", f"for {mins} mins"])
    else:
        hrs = mins / 60
        word = {1: "an hour", 1.5: "an hour and a half", 2: "two hours", 3: "three hours"}.get(hrs)
        s = C([f"for {hrs:g} hour{'s' if hrs != 1 else ''}", f"{hrs:g} ghante ka"] + ([f"for {word}"] if word else []))
    return s, mins


# ---------------------------------------------------------------- builders

def act(tool, **args):
    return {"tool": tool, "args": args}


def ex_web():
    if R.random() < 0.25:
        s, q = hinglish_search()
        return C(["{s}", "zara check karo {s}", "{s} batao", "google karo {s}", "pata karo {s}"]).format(s=s), \
            act("web_search", query=q)
    t, q = search_pair()
    if R.random() < 0.10 and WORDS:     # v3 used 0.35: random-word topics taught it to drop context
        t = q = open_topic()
    s = C(["{t}", "search {t}", "look up {t}", "google {t}", "can you find {t}", "check {t}", "what's the {t}",
           "find out {t}", "search the web for {t}", "do a quick research on {t}", "{t} search karo",
           "i want to know {t}", "tell me {t}", "quickly check {t}", "get me {t}", "what is the {t}",
           "any idea about {t}", "browse for {t}", "research {t}", "look into {t}"]).format(t=t)
    return s, act("web_search", query=q)


CAL_READ_DAYS = [("today", "today"), ("aaj", "today"), ("tomorrow", "tomorrow"), ("kal", "tomorrow"),
                 ("day after tomorrow", "day_after"), ("parso", "day_after"), ("this week", "week"),
                 ("is hafte", "week"), ("this morning", "today"), ("tonight", "today"),
                 ("tomorrow morning", "tomorrow"), ("tomorrow evening", "tomorrow"), ("the week", "week")]


def ex_cal_read():
    ds, d = C(CAL_READ_DAYS)
    if ds in ("aaj", "kal", "parso", "is hafte"):
        tpl = C(["{d} ka schedule batao", "{d} kya plan hai", "{d} ki meetings batao", "{d} mera calendar dikhao",
                 "{d} koi meeting hai kya", "{d} main free hoon kya", "{d} kya kya hai", "{d} ke events batao",
                 "{d} ka plan kya hai", "{d} kitni meetings hain", "{d} busy hoon kya", "{d} ka agenda sunao"])
    else:
        tpl = C(["what's on my calendar {d}", "what do i have {d}", "any meetings {d}", "what's my schedule {d}",
                 "do i have anything {d}", "am i free {d}", "read my calendar for {d}", "what's planned {d}",
                 "check my calendar {d}", "how busy am i {d}", "what meetings do i have {d}",
                 "tell me my schedule for {d}", "show my events {d}", "what's happening {d}",
                 "what's my agenda {d}", "how does {d} look", "run me through {d}", "any calls {d}",
                 "is my calendar clear {d}", "what am i doing {d}"])
    if R.random() < 0.12:
        return C(["read my calendar", "next meeting kab hai", "when is my next meeting", "what's my next meeting",
                  "check my calendar", "agli meeting kab hai", "do i have any meetings", "what's on my schedule",
                  "what's next on my calendar", "how's my day looking", "what's my day like"]), \
            act("calendar_read", day="today")
    return tpl.format(d=ds), act("calendar_read", day=d)


def ex_cal_add():
    title = event_title()
    ds, dv = spoken_day()
    ts, tv = time_for(ds)
    has_dur = R.random() < 0.4
    durs, durv = duration() if has_dur else ("", 30)
    if R.random() < 0.1:
        s = C(["schedule {t} {d}", "add {t} {d} to my calendar", "set up {t} {d}", "{d} {t} rakh do",
               "put {t} on my calendar {d}", "book {t} {d}"]).format(t=title, d=ds)
        return s, act("clarify", missing="time")
    tpl = C(["schedule {t} {d} at {time} {dur}", "add {t} to my calendar {d} at {time} {dur}",
             "book {t} {d} {time} {dur}", "put {t} on {d} at {time} {dur}", "create an event {t} {d} at {time} {dur}",
             "{d} {time} {t} rakh do {dur}", "{d} {time} ko {t} schedule karo {dur}", "set a meeting {t} {d} at {time}",
             "block {time} {d} for {t} {dur}", "make a calendar entry {t} {d} {time}", "pencil in {t} {d} at {time}",
             "{t} {d} at {time} {dur}", "new event {t} {d} {time} {dur}", "{d} {time} pe {t} daal do {dur}",
             "calendar mein {t} add karo {d} {time}", "i have {t} {d} at {time} add it {dur}"])
    s = tpl.format(t=title, d=ds, time=ts, dur=durs)
    return s, act("calendar_add", title=title, day=dv, time=tv, duration_min=durv)


def ex_reminder():
    hinglish = R.random() < 0.3
    title = remind_title(hinglish)
    r = R.random()
    if hinglish:
        if r < 0.3:
            return C(["yaad dilana {t}", "yaad dila dena ki {t}", "reminder laga do {t}", "{t} yaad dilana"]).format(t=title), \
                act("reminder_add", title=title, day="", time="")
        ds, dv = C([("kal", "tomorrow"), ("aaj", "today"), ("parso", "day_after"), ("kal subah", "tomorrow")] +
                   [(f"{d} ko", d) for d in WEEKDAYS])
        if r < 0.5:
            return f"{ds} yaad dilana {title}", act("reminder_add", title=title, day=dv, time="")
        ts, tv = time_for(ds)
        if r < 0.7:
            return C(["{time} yaad dilana {t}", "{time} pe reminder laga do {t}"]).format(time=ts, t=title), \
                act("reminder_add", title=title, day="", time=tv)
        return C(["{d} {time} yaad dilana {t}", "{d} {time} pe yaad dila dena {t}"]).format(d=ds, time=ts, t=title), \
            act("reminder_add", title=title, day=dv, time=tv)
    if r < 0.25:
        s = C(["remind me to {t}", "add a reminder to {t}", "don't let me forget to {t}", "note to self {t}",
               "make a reminder to {t}", "i need to {t} remind me", "set a reminder to {t}", "remember to {t}",
               "put a reminder {t}"]).format(t=title)
        return s, act("reminder_add", title=title, day="", time="")
    ds, dv = spoken_day()
    if r < 0.45:
        return C(["remind me {d} to {t}", "{d} remind me to {t}", "set a reminder for {d} to {t}"]).format(d=ds, t=title), \
            act("reminder_add", title=title, day=dv, time="")
    ts, tv = time_for(ds)
    if r < 0.65:
        return C(["remind me at {time} to {t}", "at {time} remind me to {t}", "set a reminder for {time} to {t}",
                  "ping me at {time} to {t}", "alert me at {time} to {t}"]).format(time=ts, t=title), \
            act("reminder_add", title=title, day="", time=tv)
    s = C(["remind me to {t} {d} at {time}", "remind me at {time} {d} to {t}", "set a reminder {d} {time} to {t}",
           "ping me {d} at {time} to {t}", "{d} at {time} remind me to {t}"]).format(t=title, d=ds, time=ts)
    return s, act("reminder_add", title=title, day=dv, time=tv)


def ex_gmail():
    n = C(NAMES + ["amazon", "linkedin", "swiggy", "github", "the bank", "netflix", "uber", "irctc", "google"]) \
        if R.random() < 0.6 else made_up_name()
    s, q = C([
        ("any new emails", "is:unread"), ("check my email", "is:unread"), ("read my unread mail", "is:unread"),
        ("check my inbox", "is:unread"), ("read my emails", "is:unread"), ("mail check karo", "is:unread"),
        ("any new mail", "is:unread"), ("do i have new emails", "is:unread"), ("inbox check karo", "is:unread"),
        ("what's in my inbox", "is:unread"), ("any mail for me", "is:unread"), ("naya mail aaya kya", "is:unread"),
        (f"did {n} email me", f"from:{n}"), (f"any mail from {n}", f"from:{n}"), (f"emails from {n}", f"from:{n}"),
        (f"check if {n} replied", f"from:{n}"), (f"find {n}'s email", f"from:{n}"), (f"{n} ka mail aaya kya", f"from:{n}"),
        (f"did i hear back from {n}", f"from:{n}"), (f"latest mail from {n}", f"from:{n}"),
        (f"what did {n} send me this week", f"from:{n} newer_than:7d"), (f"{n} ke mails is hafte", f"from:{n} newer_than:7d"),
        ("important emails today", "is:important newer_than:1d"), ("any urgent mail", "is:important newer_than:1d"),
        ("koi zaroori mail hai kya", "is:important newer_than:1d")] + [
        (C(["any emails about the {x}", "search my mail for {x}", "find the {x} email", "mail mein {x} dhundo",
            "look for the {x} in my email", "check mail for the {x}"]).format(x=x), x)
        for x in [C(["invoice", "offer letter", "flight tickets", "contract", "receipt", "meeting", "otp",
                     "order confirmation", "salary slip", "hotel booking", "refund", "exam results", "password reset"])]])
    return s, act("gmail_search", query=q)


MESSAGES = [("the meeting is moved to friday", "Meeting moved to Friday"), ("i'll send the report by tonight", "Report by tonight"),
            ("thanks for the help yesterday", "Thank you"), ("can we reschedule our call", "Reschedule our call"),
            ("the invoice is attached", "Invoice"), ("i'm running ten minutes late", "Running late"),
            ("i'm not feeling well and will take the day off", "Sick leave"), ("the build is fixed", "Build fixed"),
            ("please share the final numbers", "Final numbers"), ("the payment has been sent", "Payment sent"),
            ("i'll be there by six", "Arriving by six"), ("congratulations on the launch", "Congratulations"),
            ("can you review my pull request", "Review request"), ("the venue is booked", "Venue booked"),
            ("let's meet next week instead", "Meet next week"), ("happy birthday", "Happy birthday")]
HI_MESSAGES = [("meeting friday ko shift ho gayi hai", "Meeting friday ko", "Meeting friday ko shift ho gayi hai."),
               ("main thoda late aaunga", "Late aaunga", "Main thoda late aaunga."),
               ("payment kar diya hai", "Payment done", "Payment kar diya hai."),
               ("kal ki call cancel hai", "Call cancel", "Kal ki call cancel hai.")]


MSG_TEMPLATES = ["the {t} is ready", "i'll send the {t} by {w}", "can we move the {t} to {d}", "please share the {t}",
                 "i'm running late for the {t}", "the {t} is cancelled {w}", "thanks for the {t}", "the {t} looks good",
                 "i've uploaded the {t}", "can you review the {t}", "the {t} is postponed to {d}", "i need the {t} {w}",
                 "the {t} went well", "let's discuss the {t} {w}", "i'll miss the {t} {w}", "the {t} has been approved"]
WHEN = ["today", "tonight", "tomorrow", "this week", "by friday", "next week", "in an hour"]
THINGS = ["report", "invoice", "demo", "slides", "contract", "budget", "proposal", "design", "build", "meeting",
          "call", "draft", "deck", "payment", "order", "workshop", "interview", "launch", "review", "photos"]
SUBJECT_SKIP = {"the", "i'll", "i'm", "i've", "please", "can", "we", "you", "let's", "i", "for", "thanks"}


def subject_of(message):
    """The rule the model learns: a short title from the message's first content words."""
    words = [w for w in message.split() if w not in SUBJECT_SKIP]
    return " ".join(words[:4]).capitalize()


def compose_message():
    thing = C(THINGS) if R.random() < 0.6 or not WORDS else C(WORDS)
    return C(MSG_TEMPLATES).format(t=thing, w=C(WHEN), d=C(WEEKDAYS))


def ex_email_draft():
    n = person()
    to = n if R.random() < 0.7 or " " in n else f"{n}@{C(DOMAINS)}"
    if R.random() < 0.2:
        b, subj, body = C(HI_MESSAGES)
        if R.random() < 0.12:
            return C(["mail likho ki {b}", "email bhejo ki {b}"]).format(b=b), act("clarify", missing="recipient")
        return C(["{to} ko mail karo ki {b}", "{to} ko email bhejo ki {b}", "{to} ko mail likho {b}"]).format(to=to, b=b), \
            act("email_draft", to=to, subject=subj, body=body)
    if R.random() < 0.6:
        b = compose_message()
        subj = subject_of(b)
    else:
        b, subj = C(MESSAGES)
    if R.random() < 0.12:
        s = C(["draft an email saying {b}", "write a mail saying {b}", "send an email that {b}", "email saying {b}"]).format(b=b)
        return s, act("clarify", missing="recipient")
    s = C(["email {to} saying {b}", "draft an email to {to} that {b}", "write a mail to {to} {b}",
           "send {to} a mail saying {b}", "{to} ko mail karo ki {b}", "write to {to} that {b}", "mail {to} that {b}",
           "shoot {to} an email saying {b}", "let {to} know by email that {b}", "compose an email to {to} saying {b}"]
          ).format(to=to, b=b)
    return s, act("email_draft", to=to, subject=subj, body=b[0].upper() + b[1:] + ".")


def ex_drive():
    q = C(DRIVE_Q) if R.random() < 0.85 or not WORDS else open_topic()
    s = C(["find my {q} in drive", "open the {q} from google drive", "search drive for {q}", "where is my {q}",
           "drive mein {q} dhundo", "get the {q} doc", "pull up the {q}", "open my {q}", "where did i keep the {q}",
           "show me the {q} file", "{q} wali file nikalo", "fetch the {q} from my drive"]).format(q=q)
    return s, act("drive_search", query=q)


def ex_memory():
    s, q = C(MEMORY_Q)
    v = dict(n=person() if R.random() < 0.5 else C(NAMES), x=C(MEM_X) if R.random() < 0.6 or not WORDS else C(WORDS),
             y=C(MEM_Y))
    return s.format(**v), act("memory_search", query=q.format(**v))


def ex_music():
    s, a = C([("play music", "play"), ("pause", "pause"), ("pause the music", "pause"), ("next song", "next"),
              ("skip this", "next"), ("previous song", "previous"), ("go back a song", "previous"),
              ("gaana chalao", "play"), ("gaana band karo", "pause"), ("agla gaana", "next"), ("resume music", "play"),
              ("put on some songs", "play"), ("start the music", "play"), ("keep playing", "play"),
              ("stop the song", "pause"), ("mute the music", "pause"), ("music band karo", "pause"),
              ("skip", "next"), ("skip this track", "next"), ("change the song", "next"), ("agla track", "next"),
              ("play the previous one", "previous"), ("replay the last song", "previous"), ("pichla gaana", "previous"),
              ("back to the last track", "previous")])
    return s, act("music", action=a)


def ex_call():
    who = C(["claude", "chatgpt", "meta"])
    spoken = {"claude": ["claude", "cloud", "clod", "clawed", "claud"], "chatgpt": ["chatgpt", "chat gpt", "gpt", "chat g p t"],
              "meta": ["meta ai", "llama", "meta", "lama"]}[who]
    s = C(["connect me to {w}", "talk to {w}", "open {w}", "call {w}", "{w} se baat karao", "let me speak to {w}",
           "switch to {w}", "bring {w} in", "put me through to {w}", "{w} ko call karo"]).format(w=C(spoken))
    return s, act("call_assistant", who=who)


SIMPLE = {
    "whisper": ["whisper me something", "give me a hint", "help me reply", "what should i say", "kya bolun",
                "feed me a line", "what's a good comeback", "suggest a reply", "help me answer this", "kya jawab du",
                "what do i tell her", "prompt me"],
    "bookmark": ["bookmark this", "save this moment", "remember this", "mark this", "isko save karo", "clip this",
                 "flag this bit", "note this down", "save the last minute", "yeh save kar lo"],
    "briefing": ["start my briefing", "give me my morning briefing", "brief me", "what's my briefing",
                 "news briefing chalao", "what did i miss", "morning update", "catch me up", "daily summary",
                 "aaj ka update do"],
    "sleep": ["go to sleep", "okay that's enough you can go off", "power down", "so jao", "goodnight edith",
              "stand by", "sleep mode", "turn yourself off", "that's all thanks", "band ho jao"],
    "stop": ["stop", "stop talking", "cancel", "never mind", "bas", "ruk jao", "shut up", "hold on stop",
             "enough", "quiet", "chup", "abort", "leave it"],
}


def ex_simple():
    tool = C(list(SIMPLE))
    return C(SIMPLE[tool]), act(tool)


def ex_chat():
    return C(CHAT), act("chat")


BUILDERS = [(ex_web, 18), (ex_cal_read, 7), (ex_cal_add, 12), (ex_reminder, 12), (ex_gmail, 8),
            (ex_email_draft, 8), (ex_drive, 5), (ex_memory, 6), (ex_music, 5), (ex_call, 3),
            (ex_simple, 8), (ex_chat, 12)]

# ---------------------------------------------------------------- speech-recognition noise

WAKE = ["", "", "", "edith ", "edith ", "hey edith ", "edit ", "eddie ", "adit ", "edith's ", "okay edith ",
        "hi edith ", "eadie "]
FILLER = ["", "", "", "", "um ", "uh ", "so ", "yaar ", "please ", "can you ", "could you ", "hey ", "okay ",
          "i want you to ", "just ", "acha "]
TAIL = ["", "", "", "", " please", " yaar", " jaldi", " for me", " na", " now", " quickly", " thanks"]
HOMOPHONES = {"to": "two", "for": "four", "mail": "male", "remind": "remained", "calendar": "calender",
              "meet": "meat", "write": "right", "email": "e-mail", "tomorrow": "tomorow", "weather": "whether",
              "reminder": "remainder", "schedule": "shedule", "search": "surch", "inbox": "in box"}


def noisy(text):
    t = C(WAKE) + C(FILLER) + text + C(TAIL)
    words = t.split()
    if R.random() < 0.18:   # one speech-recognition slip
        idx = [i for i, w in enumerate(words) if w in HOMOPHONES]
        if idx:
            i = C(idx)
            words[i] = HOMOPHONES[words[i]]
    t = " ".join(words)
    if R.random() < 0.3:
        t = t.capitalize()
    if R.random() < 0.15:
        t += C([".", "?", ""])
    return t


def split_of(core):
    """Whole requests go to one split, so the test set holds sentences never seen in training
    (not just the same sentence with a different wake word)."""
    h = sum(ord(c) * (i + 1) for i, c in enumerate(core)) % 100
    return "test" if h < 6 else "val" if h < 10 else "train"


def build(n):
    tools, weights = zip(*BUILDERS)
    splits = {"train": [], "val": [], "test": []}
    seen = set()
    total, tries = 0, 0
    while total < n and tries < n * 50:
        tries += 1
        s, a = R.choices(tools, weights)[0]()
        s = " ".join(s.split())
        u = noisy(s)
        if u in seen or " ".join(u.lower().strip(" .?").split()) in BENCH:
            continue
        seen.add(u)
        splits[split_of(s)].append(
            {"prompt": prompt(u), "completion": json.dumps(a, ensure_ascii=False, separators=(",", ":"))})
        total += 1
    return splits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60000)
    ap.add_argument("--out", default="data")
    args = ap.parse_args()
    splits = build(args.n)
    os.makedirs(args.out, exist_ok=True)
    for v in splits.values():
        R.shuffle(v)
    for k, v in splits.items():
        with open(os.path.join(args.out, f"{k}.jsonl"), "w", encoding="utf-8") as f:
            for r in v:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(k, len(v))


if __name__ == "__main__":
    main()
