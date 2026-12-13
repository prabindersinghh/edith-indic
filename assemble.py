"""Before and after Adaption.

    python assemble.py prep                       # seeds/adapt_input.jsonl (id, prompt=utterance, completion)
    python assemble.py build <adapted.jsonl>      # train/train.jsonl + train/val.jsonl + data_report.json

`build` takes the rows Adaptive Data returned (English seeds + Hindi + Punjabi translations), and:
  * restores the gold JSON action from our own seed by `id` (the action is never trusted to a
    translator: tool names, keys and normalised slots must be byte-exact),
  * keeps a translated row only if its utterance is mostly in the target script
    (Devanagari for Hindi, Gurmukhi for Punjabi) and is not just the English copied back,
  * drops any row whose utterance is in EarBench-Indic / EarBench v0 (decontamination),
  * adds the Roman-Punjabi rows and the English/Hinglish replay rows,
  * writes prompt = EDITH's fixed action prompt, completion = the JSON action.
"""
import collections
import json
import random
import re
import sys

from earbench.items import ITEMS as V0
from earbench_indic import ITEMS as INDIC
from schema import TOOLS, prompt

CHAT_EN = ["how are you", "tell me a joke", "what can you do", "thank you", "who are you", "good morning",
           "i'm feeling tired", "explain recursion simply", "motivate me", "you're awesome", "what should i name my startup",
           "give me a quick tip for public speaking", "say something funny", "write a two line poem", "okay cool",
           "i had a long day", "i'm bored", "tell me a fun fact", "good night", "that was helpful", "should i take a break",
           "what's your favourite colour", "give me a riddle", "explain gravity like i'm five", "what's a good habit to start",
           "i'm stressed about exams", "roast me a little", "you are very helpful", "what is the meaning of life",
           "do you like music", "tell me something interesting", "i need some motivation today"]


def norm(s):
    return " ".join(re.sub(r"[^\w\s:]", " ", str(s).lower()).split())


BENCH = {norm(u) for u, *_ in INDIC} | {norm(u) for u, *_ in V0}


def script_share(s, lo, hi):
    letters = [ch for ch in s if ch.isalpha()]
    return sum(lo <= ord(ch) <= hi for ch in letters) / len(letters) if letters else 0.0


def foreign_script(s):
    """True if the text has letters outside Latin, Devanagari and Gurmukhi (translator glitches,
    e.g. Thai letters inside a Hindi word)."""
    for ch in s:
        if ch.isalpha():
            o = ord(ch)
            if not (o < 0x250 or 0x0900 <= o <= 0x097F or 0x0A00 <= o <= 0x0A7F):
                return True
    return False


def lang_of(s):
    if script_share(s, 0x0900, 0x097F) > 0.6:
        return "hi_deva"
    if script_share(s, 0x0A00, 0x0A7F) > 0.6:
        return "pa_guru"
    return "latin"


def valid_action(a):
    try:
        o = json.loads(a)
    except Exception:
        return False
    return o.get("tool") in TOOLS and set(o.get("args", {})) <= set(TOOLS[o["tool"]]) | {"duration_min"}


def prep():
    rows = [json.loads(l) for l in open("seeds/en_seeds.jsonl", encoding="utf-8")]
    rows += [{"utterance": c, "completion": json.dumps({"tool": "chat", "args": {}}, separators=(",", ":"))} for c in CHAT_EN]
    with open("seeds/adapt_input.jsonl", "w", encoding="utf-8") as f:
        for i, r in enumerate(rows):
            f.write(json.dumps({"id": f"s{i:05d}", "prompt": r["utterance"], "completion": r["completion"]}, ensure_ascii=False) + "\n")
    print("adapt_input", len(rows))


def pick(row, *names):
    for n in names:
        if n in row and row[n] not in (None, ""):
            return row[n]
    return None


def build(adapted_path):
    gold = {}
    for l in open("seeds/adapt_input.jsonl", encoding="utf-8"):
        r = json.loads(l)
        gold[r["id"]] = r
    report = collections.Counter()
    out, seen = [], set()
    for l in open(adapted_path, encoding="utf-8"):
        r = json.loads(l)
        report["adapted_rows"] += 1
        rid = pick(r, "id", "context_id")
        if rid is None and isinstance(r.get("context"), dict):
            rid = r["context"].get("id")
        utt = pick(r, "prompt", "instruction", "input", "question")
        if rid not in gold or not utt:
            report["drop_no_id_or_prompt"] += 1
            continue
        if foreign_script(utt):
            report["drop_foreign_script"] += 1
            continue
        lang = lang_of(utt)
        if lang == "latin":
            lang = "en"
            if norm(utt) != norm(gold[rid]["prompt"]):
                report["en_rephrased"] += 1
        if norm(utt) in BENCH:
            report["drop_bench"] += 1
            continue
        if (norm(utt), lang) in seen:
            report["drop_dup"] += 1
            continue
        seen.add((norm(utt), lang))
        comp = gold[rid]["completion"]
        if pick(r, "completion", "output", "response") != comp:
            report["completion_rewritten_by_platform_restored"] += 1
        out.append({"prompt": prompt(utt), "completion": comp, "lang": lang, "src": "adaptive_data", "seed_id": rid})
        report["keep_" + lang] += 1

    for name, lang_default in (("pa_rom", "pa_rom"), ("mix_en_hinglish", None), ("native", None)):
        for l in open(f"seeds/{name}.jsonl", encoding="utf-8"):
            r = json.loads(l)
            if norm(r["utterance"]) in BENCH or not valid_action(r["completion"]):
                report["drop_bench_or_invalid_" + name] += 1
                continue
            out.append({"prompt": prompt(r["utterance"]), "completion": r["completion"], "lang": r.get("lang", lang_default),
                        "src": name})
            report["keep_" + (r.get("lang") or lang_default)] += 1

    assert all(valid_action(r["completion"]) for r in out)
    random.Random(12).shuffle(out)
    n_val = max(200, len(out) // 25)
    import os
    OUT = os.environ.get("OUT", "train"); os.makedirs(OUT, exist_ok=True)
    for name, part in (("val", out[:n_val]), ("train", out[n_val:])):
        with open(f"{OUT}/{name}.jsonl", "w", encoding="utf-8") as f:
            for r in part:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    report["train"] = len(out) - n_val
    report["val"] = n_val
    report["by_tool"] = dict(collections.Counter(json.loads(r["completion"])["tool"] for r in out))
    json.dump(report, open(f"{OUT}/data_report.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps(report, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    {"prep": lambda: prep(), "build": lambda: build(sys.argv[2])}[sys.argv[1]]()
