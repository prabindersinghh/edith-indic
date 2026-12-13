"""Native-script rows for the actions Adaption Visualize flagged as under-represented in Hindi and
Punjabi (music, sleep, Punjabi calendar_add) plus the short single-word actions and time phrasing.

    python native_rows.py --n 2400 --out seeds/native.jsonl
"""
import argparse
import json
import random

import generate as G

R = random.Random(99)
act = G.act

HI = {
    "days": [("आज", "today"), ("कल", "tomorrow"), ("परसों", "day_after")],
    "week": {"monday": "सोमवार", "tuesday": "मंगलवार", "wednesday": "बुधवार", "thursday": "गुरुवार",
             "friday": "शुक्रवार", "saturday": "शनिवार", "sunday": "रविवार"},
    "on": "को", "parts": [(range(5, 12), "सुबह"), (range(12, 16), "दोपहर"), (range(16, 20), "शाम"), (range(20, 24), "रात")],
    "baje": "बजे", "half": "साढ़े", "with": "के साथ",
    "acts": [("मीटिंग", "meeting"), ("कॉल", "call"), ("लंच", "lunch"), ("डिनर", "dinner"), ("क्लास", "class"),
             ("इंटरव्यू", "interview"), ("जिम", "gym"), ("डॉक्टर का अपॉइंटमेंट", "doctor appointment"), ("रिव्यू", "review")],
    "cal": ["{d} {t} {x} रख दो", "{d} {t} {x} शेड्यूल करो", "कैलेंडर में {d} {t} {x} डाल दो", "{d} {t} {x} फिक्स कर दो"],
    "dur": [("", 30), ("एक घंटे का", 60), ("आधे घंटे का", 30), ("डेढ़ घंटे का", 90), ("दो घंटे का", 120)],
    "music": [("गाना चलाओ", "play"), ("गाने बजाओ", "play"), ("म्यूजिक चालू करो", "play"), ("कोई गाना लगाओ", "play"),
              ("गाना रोको", "pause"), ("म्यूजिक बंद करो", "pause"), ("गाना रोक दो", "pause"), ("आवाज़ बंद करो गाने की", "pause"),
              ("अगला गाना", "next"), ("अगला गाना चलाओ", "next"), ("यह गाना बदलो", "next"), ("स्किप करो", "next"),
              ("पिछला गाना", "previous"), ("पिछला गाना लगाओ", "previous"), ("वापस पिछले गाने पर जाओ", "previous")],
    "simple": {"sleep": ["सो जाओ", "अब सो जाओ", "बंद हो जाओ", "स्लीप मोड में जाओ", "आराम करो एडिथ", "बस अब बंद हो जाओ"],
               "stop": ["रुको", "रुक जाओ", "बस", "चुप हो जाओ", "रहने दो", "कैंसल करो", "छोड़ो"],
               "bookmark": ["इसे सेव करो", "यह याद रखो", "इसे मार्क कर दो", "यह हिस्सा सेव कर लो"],
               "briefing": ["आज की ब्रीफिंग दो", "आज का अपडेट बताओ", "मुझे अपडेट करो", "क्या छूट गया बताओ"],
               "whisper": ["क्या बोलूँ", "क्या जवाब दूँ", "कोई अच्छा जवाब बताओ", "मदद करो जवाब देने में"],
               "chat": ["कैसे हो", "धन्यवाद", "शुक्रिया एडिथ", "तुम कौन हो", "मुझे बोर हो रहा है", "कुछ अच्छा बोलो"]},
}
PA = {
    "days": [("ਅੱਜ", "today"), ("ਕੱਲ੍ਹ", "tomorrow"), ("ਪਰਸੋਂ", "day_after")],
    "week": {"monday": "ਸੋਮਵਾਰ", "tuesday": "ਮੰਗਲਵਾਰ", "wednesday": "ਬੁੱਧਵਾਰ", "thursday": "ਵੀਰਵਾਰ",
             "friday": "ਸ਼ੁੱਕਰਵਾਰ", "saturday": "ਸ਼ਨੀਵਾਰ", "sunday": "ਐਤਵਾਰ"},
    "on": "ਨੂੰ", "parts": [(range(5, 12), "ਸਵੇਰੇ"), (range(12, 16), "ਦੁਪਹਿਰ"), (range(16, 20), "ਸ਼ਾਮ"), (range(20, 24), "ਰਾਤ")],
    "baje": "ਵਜੇ", "half": "ਸਾਢੇ", "with": "ਨਾਲ",
    "acts": [("ਮੀਟਿੰਗ", "meeting"), ("ਕਾਲ", "call"), ("ਲੰਚ", "lunch"), ("ਡਿਨਰ", "dinner"), ("ਕਲਾਸ", "class"),
             ("ਇੰਟਰਵਿਊ", "interview"), ("ਜਿਮ", "gym"), ("ਡਾਕਟਰ ਦੀ ਅਪੌਇੰਟਮੈਂਟ", "doctor appointment"), ("ਰਿਵਿਊ", "review")],
    "cal": ["{d} {t} {x} ਰੱਖ ਦਿਓ", "{d} {t} {x} ਸ਼ੈਡਿਊਲ ਕਰੋ", "ਕੈਲੰਡਰ ਵਿੱਚ {d} {t} {x} ਪਾ ਦਿਓ", "{d} {t} {x} ਫਿਕਸ ਕਰ ਦਿਓ"],
    "dur": [("", 30), ("ਇੱਕ ਘੰਟੇ ਦੀ", 60), ("ਅੱਧੇ ਘੰਟੇ ਦੀ", 30), ("ਡੇਢ ਘੰਟੇ ਦੀ", 90), ("ਦੋ ਘੰਟੇ ਦੀ", 120)],
    "music": [("ਗਾਣਾ ਚਲਾਓ", "play"), ("ਗਾਣੇ ਲਾ ਦਿਓ", "play"), ("ਮਿਊਜ਼ਿਕ ਚਾਲੂ ਕਰੋ", "play"), ("ਕੋਈ ਗਾਣਾ ਲਾਓ", "play"),
              ("ਗਾਣਾ ਰੋਕੋ", "pause"), ("ਮਿਊਜ਼ਿਕ ਬੰਦ ਕਰੋ", "pause"), ("ਗਾਣਾ ਰੋਕ ਦਿਓ", "pause"),
              ("ਅਗਲਾ ਗਾਣਾ", "next"), ("ਅਗਲਾ ਗਾਣਾ ਲਾਓ", "next"), ("ਇਹ ਗਾਣਾ ਬਦਲੋ", "next"), ("ਸਕਿੱਪ ਕਰੋ", "next"),
              ("ਪਿਛਲਾ ਗਾਣਾ", "previous"), ("ਪਿਛਲਾ ਗਾਣਾ ਚਲਾਓ", "previous"), ("ਪਿਛਲੇ ਗਾਣੇ ਤੇ ਵਾਪਸ ਜਾਓ", "previous")],
    "simple": {"sleep": ["ਸੌਂ ਜਾਓ", "ਹੁਣ ਸੌਂ ਜਾਓ", "ਬੰਦ ਹੋ ਜਾਓ", "ਸਲੀਪ ਮੋਡ ਵਿੱਚ ਜਾਓ", "ਆਰਾਮ ਕਰੋ ਐਡਿਥ"],
               "stop": ["ਰੁਕੋ", "ਰੁਕ ਜਾਓ", "ਬੱਸ", "ਚੁੱਪ ਕਰੋ", "ਰਹਿਣ ਦਿਓ", "ਕੈਂਸਲ ਕਰੋ", "ਛੱਡੋ"],
               "bookmark": ["ਇਸਨੂੰ ਸੇਵ ਕਰੋ", "ਇਹ ਯਾਦ ਰੱਖੋ", "ਇਸਨੂੰ ਮਾਰਕ ਕਰ ਦਿਓ", "ਇਹ ਹਿੱਸਾ ਸੇਵ ਕਰ ਲਓ"],
               "briefing": ["ਅੱਜ ਦੀ ਬ੍ਰੀਫਿੰਗ ਦਿਓ", "ਮੈਨੂੰ ਅਪਡੇਟ ਕਰੋ", "ਕੀ ਰਹਿ ਗਿਆ ਦੱਸੋ", "ਅੱਜ ਦਾ ਹਾਲ ਦੱਸੋ"],
               "whisper": ["ਕੀ ਬੋਲਾਂ", "ਕੀ ਜਵਾਬ ਦਿਆਂ", "ਕੋਈ ਵਧੀਆ ਜਵਾਬ ਦੱਸੋ", "ਜਵਾਬ ਦੇਣ ਵਿੱਚ ਮਦਦ ਕਰੋ"],
               "chat": ["ਤੁਸੀਂ ਕਿਵੇਂ ਹੋ", "ਧੰਨਵਾਦ", "ਸ਼ੁਕਰੀਆ ਐਡਿਥ", "ਤੁਸੀਂ ਕੌਣ ਹੋ", "ਮੈਂ ਬੋਰ ਹੋ ਰਿਹਾ ਹਾਂ", "ਕੋਈ ਚੰਗੀ ਗੱਲ ਦੱਸੋ"]},
}
NAMES_N = {"hi": {"rahul": "राहुल", "priya": "प्रिया", "aman": "अमन", "neha": "नेहा", "karan": "करण", "riya": "रिया", "vikram": "विक्रम",
                  "pooja": "पूजा", "sahil": "साहिल", "ananya": "अनन्या", "rohit": "रोहित", "sneha": "स्नेहा"},
           "pa": {"harpreet": "ਹਰਪ੍ਰੀਤ", "gurpreet": "ਗੁਰਪ੍ਰੀਤ", "simran": "ਸਿਮਰਨ", "jaspreet": "ਜਸਪ੍ਰੀਤ", "manpreet": "ਮਨਪ੍ਰੀਤ",
                  "navneet": "ਨਵਨੀਤ", "sukhman": "ਸੁਖਮਨ", "yuvraj": "ਯੁਵਰਾਜ", "mehak": "ਮਹਿਕ", "taran": "ਤਰਨ", "baljit": "ਬਲਜੀਤ", "noor": "ਨੂਰ"}}


def tm(L):
    h = R.randint(6, 23)
    m = R.choice([0, 0, 0, 30])
    h12 = h % 12 or 12
    part = next(p for rng, p in L["parts"] if h in rng)
    s = f"{part} {L['half']} {h12} {L['baje']}" if m == 30 else f"{part} {h12} {L['baje']}"
    return s, f"{h:02d}:{m:02d}"


def day(L):
    if R.random() < 0.35:
        en = R.choice(list(L["week"]))
        return f"{L['week'][en]} {L['on']}", en
    return R.choice(L["days"])


def row(lang, L):
    k = R.random()
    if k < 0.45:                                   # calendar_add (+ clarify when no time)
        a, ae = R.choice(L["acts"])
        code = "hi" if lang == "hi_deva" else "pa"
        if R.random() < 0.5 and ae not in ("gym", "doctor appointment"):
            en, nat = R.choice(list(NAMES_N[code].items()))
            x, title = f"{nat} {L['with']} {a}", f"{ae} with {en}"
        else:
            x, title = a, ae
        ds, dv = day(L)
        if R.random() < 0.12:
            return R.choice(L["cal"]).format(d=ds, t="", x=x), act("clarify", missing="time")
        ts, tv = tm(L)
        dur, dm = R.choice(L["dur"])
        s = R.choice(L["cal"]).format(d=ds, t=ts, x=(f"{dur} {x}" if dur else x))
        return s, act("calendar_add", title=title, day=dv, time=tv, duration_min=dm)
    if k < 0.70:
        s, a = R.choice(L["music"])
        return s, act("music", action=a)
    tool = R.choice(list(L["simple"]))
    return R.choice(L["simple"][tool]), act(tool)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2400)
    ap.add_argument("--out", default="seeds/native.jsonl")
    a = ap.parse_args()
    seen, out = set(), []
    tries = 0
    while len(out) < a.n and tries < a.n * 40:
        tries += 1
        lang = R.choice(["hi_deva", "pa_guru"])
        s, ac = row(lang, HI if lang == "hi_deva" else PA)
        s = " ".join(s.split())
        if R.random() < 0.25:
            s = R.choice(["एडिथ " if lang == "hi_deva" else "ਐਡਿਥ ", "edith ", ""]) + s
        if (s, lang) in seen:
            continue
        seen.add((s, lang))
        out.append({"utterance": s, "completion": json.dumps(ac, ensure_ascii=False, separators=(",", ":")),
                    "tool": ac["tool"], "lang": lang})
    with open(a.out, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("native", len(out))


if __name__ == "__main__":
    main()
