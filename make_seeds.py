"""Seed data for EDITH-Indic.

1. English seeds: clean English requests from EDITH's own generator (generate.py builders, before
   ASR noise), Hinglish rows filtered out. These go to Adaption Adaptive Data, which translates
   the *utterance* into Hindi (Devanagari) and Punjabi (Gurmukhi). The JSON action stays the
   canonical English action, so every translated row is still exactly right.
2. Roman-Punjabi rows: written from templates here (Adaption's translator emits native script,
   but people also speak/type Punjabi in Latin script, and ASR often outputs it that way).
3. Hinglish + English rows: a slice of the original v4-style generator output (with ASR noise),
   so the model keeps what EDITH-Tiny already does well.

    python make_seeds.py --en 3000 --rom 2500 --mix 3000 --out seeds
"""
import argparse
import json
import os
import random
import re

import generate as G
from earbench_indic import ITEMS as INDIC
from schema import prompt

HING = set("""karo kar karna hai hain ka ki ke ko se mein pe kya batao dikhao chalao lagao yaad dilana dila
dena rakh do daal laga kal aaj parso subah shaam raat dopahar baje saade baat karao bhejo likho dhundo
wali nikalo gaana agla pichla band ruk jao bas chup yeh isko kitna kitni kitne kahan kab hafte zara pata
mausam barish bhav khabar taaza sunao kaun kaise ho haal tum mera meri mere""".split())

R = random.Random(2026)


def norm(s):
    return " ".join(re.sub(r"[^\w\s:]", " ", s.lower()).split())


BENCH = {norm(u) for u, *_ in INDIC} | G.BENCH


def is_english(s):
    return not (set(norm(s).split()) & HING)


def english_seeds(n):
    tools, weights = zip(*G.BUILDERS)
    out, seen, tries = [], set(), 0
    while len(out) < n and tries < n * 80:
        tries += 1
        s, a = R.choices(tools, weights)[0]()
        s = " ".join(s.split())
        if not is_english(s) or norm(s) in seen or norm(s) in BENCH:
            continue
        seen.add(norm(s))
        out.append({"utterance": s, "completion": json.dumps(a, ensure_ascii=False, separators=(",", ":")),
                    "tool": a["tool"]})
    return out


# ------------------------------------------------------------------ Roman Punjabi templates
PA_DAYS = [("aj", "today"), ("ajj", "today"), ("kal", "tomorrow"), ("parson", "day_after"), ("parso", "day_after")]
PA_WEEK = {"monday": "somvaar", "tuesday": "mangalvaar", "wednesday": "budhvaar", "thursday": "veervaar",
           "friday": "shukarvaar", "saturday": "shanivaar", "sunday": "aitvaar"}
PA_PART = [(range(5, 12), ["savere", "subah"]), (range(12, 16), ["dupehar"]), (range(16, 20), ["sham", "shaam"]),
           (range(20, 24), ["raat"])]
NUMW = {1: "ik", 2: "do", 3: "tin", 4: "char", 5: "panj", 6: "chhe", 7: "satt", 8: "atth", 9: "nau", 10: "das",
        11: "giaraan", 12: "baraan"}


def pa_time(lo=6, hi=23):
    h = R.randint(lo, hi)
    m = R.choice([0, 0, 0, 30, 15, 45])
    h12 = h % 12 or 12
    part = next(R.choice(p) for rng, p in PA_PART if h in rng) if h >= 5 else "raat"
    hw = str(h12) if R.random() < 0.6 else NUMW[h12]
    if m == 0:
        s = f"{part} {hw} vaje"
    elif m == 30:
        s = f"{part} saadhe {hw} vaje" if h12 not in (1, 2) else f"{part} {hw}:30 vaje"
    elif m == 15:
        s = f"{part} savaa {hw} vaje"
    else:
        nxt = (h12 % 12) + 1
        s = f"{part} paune {nxt} vaje"     # "quarter to nxt" = h:45
        return s, f"{h:02d}:45"
    return s, f"{h:02d}:{m:02d}"


def pa_day():
    if R.random() < 0.3:
        en = R.choice(list(PA_WEEK))
        return R.choice([f"{PA_WEEK[en]} nu", PA_WEEK[en], f"agle {PA_WEEK[en]}"]), en
    return R.choice(PA_DAYS)


PA_SEARCH = [("{c} vich aj mausam kiddan da aa", "weather in {c} today"), ("kal {c} vich meeh paega", "rain in {c} tomorrow"),
             ("{p} di keemat pata karo", "{p} price"), ("{p} de reviews dasso", "{p} reviews"),
             ("{t} da score ki aa", "{t} match score"), ("{e} di taaza khabar dasso", "news about {e}"),
             ("{c} ton {c2} di train kado aa", "train {c} to {c2}"), ("{c} ton {c2} kinni door aa", "distance {c} to {c2}"),
             ("nede {x} kithe aa", "nearest {x}"), ("{h} kiven karida", "how to {h}"), ("google karo {c} vich best khana", "best restaurants in {c}"),
             ("sone da bhaa ki chal reha", "gold rate today"), ("dollar da rate kinna aa", "usd to inr rate")]
PA_REM = [("{n} nu phone karna", "call {n}"), ("dudh liauna", "buy milk"), ("{b} da bill bharna", "pay the {b} bill"),
          ("dawai laini", "take medicine"), ("{w} jama karauna", "submit the {w}"), ("phone charge karna", "charge my phone"),
          ("paudeyan nu paani dena", "water the plants"), ("{n} nu birthday wish karna", "wish {n} happy birthday"),
          ("gym jana", "go to the gym"), ("code push karna", "push the code"), ("darwaza band karna", "lock the door")]
PA_ACT = [("meeting", "meeting"), ("call", "call"), ("lunch", "lunch"), ("dinner", "dinner"), ("class", "class"),
          ("doctor di appointment", "doctor appointment"), ("gym", "gym"), ("interview", "interview"), ("review", "review")]


def ex_rom():
    r = R.random()
    v = dict(c=R.choice(G.CITIES), c2=R.choice(G.CITIES), p=R.choice(G.PRODUCTS), t=R.choice(G.TEAMS),
             e=R.choice(G.ENTITIES), x=R.choice(G.THINGS_NEAR), h=R.choice(G.HOWTO), n=R.choice(G.NAMES),
             b=R.choice(G.FILL["b"]), w=R.choice(G.FILL["w"]))
    if r < 0.18:
        s, q = R.choice(PA_SEARCH)
        return R.choice(["{s}", "edith {s}", "zara {s}", "{s} yaar"]).format(s=s.format(**v)), G.act("web_search", query=q.format(**v))
    if r < 0.26:
        ds, d = R.choice(PA_DAYS + [("is hafte", "week"), ("ehh hafta", "week")])
        return R.choice(["{d} da program dasso", "{d} meri meetings kinniyan ne", "{d} main free haan", "{d} calendar vich ki aa",
                         "{d} koi meeting aa"]).format(d=ds), G.act("calendar_read", day=d)
    if r < 0.40:
        a, ae = R.choice(PA_ACT)
        with_p = R.random() < 0.5 and a not in ("gym", "doctor di appointment")
        title = f"{ae} with {v['n']}" if with_p else ae
        sp = f"{v['n']} naal {a}" if with_p else a
        ds, d = pa_day()
        if R.random() < 0.12:
            return f"{ds} {sp} rakh do", G.act("clarify", missing="time")
        ts, tv = pa_time()
        dur, dm = R.choice([("", 30), ("ik ghante da", 60), ("adhe ghante da", 30), ("dedh ghante da", 90), ("do ghante da", 120)])
        s = R.choice(["{d} {t} {sp} rakh do {dur}", "{d} {t} {sp} schedule karo {dur}", "calendar vich {d} {t} {sp} paa do {dur}"])
        return " ".join(s.format(d=ds, t=ts, sp=sp, dur=dur).split()), G.act("calendar_add", title=title, day=d, time=tv, duration_min=dm)
    if r < 0.56:
        sp, en = R.choice(PA_REM)
        sp, en = sp.format(**v), en.format(**v)
        k = R.random()
        if k < 0.3:
            return R.choice(["yaad karaio ki {s} aa", "{s} yaad karaio", "reminder la do {s}"]).format(s=sp), G.act("reminder_add", title=en, day="", time="")
        ds, d = pa_day()
        if k < 0.5:
            return f"{ds} {sp} yaad karaio", G.act("reminder_add", title=en, day=d, time="")
        ts, tv = pa_time()
        if k < 0.75:
            return f"{ts} {sp} da reminder la do", G.act("reminder_add", title=en, day="", time=tv)
        return f"{ds} {ts} {sp} yaad karaio", G.act("reminder_add", title=en, day=d, time=tv)
    if r < 0.64:
        n = v["n"]
        s, q = R.choice([("navi mail aayi", "is:unread"), ("inbox check karo", "is:unread"), (f"{n} di mail aayi", f"from:{n}"),
                         (f"{n} ne mail kiti", f"from:{n}"), ("mail vich invoice labho", "invoice"), ("koi zaroori mail aa", "is:important newer_than:1d")])
        return s, G.act("gmail_search", query=q)
    if r < 0.70:
        n = v["n"]
        msg = R.choice([("main thoda late aavanga", "Running late", "I will be a little late."),
                        ("meeting shukarvaar nu shift ho gayi", "Meeting moved to Friday", "The meeting has been moved to Friday."),
                        ("payment kar diti aa", "Payment done", "The payment has been made."),
                        ("report kal tak bhej davanga", "Report by tomorrow", "I will send the report by tomorrow.")])
        if R.random() < 0.15:
            return f"mail likho ki {msg[0]}", G.act("clarify", missing="recipient")
        return R.choice(["{n} nu mail karo ki {m}", "{n} nu email bhejo ki {m}"]).format(n=n, m=msg[0]), \
            G.act("email_draft", to=n, subject=msg[1], body=msg[2])
    if r < 0.75:
        q = R.choice(G.DRIVE_Q)
        return R.choice(["drive vichon {q} labho", "{q} wali file kholo", "mera {q} kithe aa"]).format(q=q), G.act("drive_search", query=q)
    if r < 0.79:
        x = R.choice(G.MEM_X)
        return f"{v['n']} ne {x} bare ki keha si", G.act("memory_search", query=f"{v['n']} {x}")
    if r < 0.86:
        s, a = R.choice([("gaana laao", "play"), ("gaane chalao", "play"), ("gaana band karo", "pause"), ("ruko gaana", "pause"),
                         ("agla gaana", "next"), ("agla track laao", "next"), ("pichla gaana", "previous"), ("pichhla gaana dubara", "previous")])
        return s, G.act("music", action=a)
    if r < 0.89:
        who, sp = R.choice([("claude", "claude"), ("claude", "cloud"), ("chatgpt", "chatgpt"), ("chatgpt", "chat gpt"), ("meta", "meta ai")])
        return R.choice(["{w} naal gall karao", "{w} nu bulao", "{w} khol do"]).format(w=sp), G.act("call_assistant", who=who)
    if r < 0.95:
        tool, phr = R.choice([("bookmark", ["eh save kar lo", "isnu mark kar do"]), ("briefing", ["aj di update dasso", "briefing suno"]),
                              ("stop", ["bas karo", "ruk jao", "chup karo"]), ("sleep", ["hun so jao", "band ho jao"]),
                              ("whisper", ["ki jawab deyan", "ki bolan"])])
        return R.choice(phr), G.act(tool)
    return R.choice(["ki haal aa", "sat sri akal", "ik joke suno", "tusi kaun ho", "bahut vadiya", "thank you ji"]), G.act("chat")


def rom_rows(n):
    out, seen = [], set()
    tries = 0
    while len(out) < n and tries < n * 60:
        tries += 1
        s, a = ex_rom()
        s = " ".join(s.split())
        u = G.noisy(s) if R.random() < 0.4 else s
        if norm(u) in seen or norm(u) in BENCH or norm(s) in BENCH:
            continue
        seen.add(norm(u))
        out.append({"utterance": u, "completion": json.dumps(a, ensure_ascii=False, separators=(",", ":")), "tool": a["tool"],
                    "lang": "pa_rom"})
    return out


def mix_rows(n):
    sp = G.build(n)
    rows = []
    for r in sp["train"]:
        u = r["prompt"].split("\nUser: ", 1)[1]
        rows.append({"utterance": u, "completion": r["completion"], "tool": json.loads(r["completion"])["tool"],
                     "lang": "en" if is_english(u) else "hi_rom"})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--en", type=int, default=3000)
    ap.add_argument("--rom", type=int, default=2500)
    ap.add_argument("--mix", type=int, default=3000)
    ap.add_argument("--out", default="seeds")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    sets = {"en_seeds": english_seeds(a.en), "pa_rom": rom_rows(a.rom), "mix_en_hinglish": mix_rows(a.mix)}
    for k, rows in sets.items():
        with open(os.path.join(a.out, f"{k}.jsonl"), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(k, len(rows))


if __name__ == "__main__":
    main()
