"""EarBench scoring. Pure Python, no model needed, so it can be tested anywhere.

Metrics (all over the whole set, and split by language, noise and tool):
  valid      the output parsed as one JSON action
  tool       the right action was picked
  slots      every structured argument is exact (day, time, duration_min, action, who,
             missing, to). These drive real behaviour, so close is not good enough.
  text       free-text arguments (query, title, subject, body) carry the same meaning,
             measured as word-overlap F1 >= 0.5 against the reference. Wording may differ;
             "calories in a banana" and "banana calories" both pass.
  success    tool + slots + text all pass: the request would have been carried out correctly.
             This is the headline number.
"""
import json
import re
import statistics
from collections import defaultdict

STRUCTURED = {"day", "time", "duration_min", "action", "who", "missing", "to"}
FREE_TEXT = {"query", "title", "subject", "body"}
STOP = {"the", "a", "an", "to", "my", "me", "for", "of", "in", "on", "at", "is", "and", "hai", "ka",
        "ki", "ke", "ko", "se", "please"}


def parse(text):
    """First JSON object in the model output, or None."""
    if text is None:
        return None
    text = text.strip()
    for stop in ("<end_of_turn>", "<|im_end|>", "<eos>", "</s>"):
        text = text.split(stop)[0]
    try:
        obj = json.loads(text)
    except Exception:
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            return None
        try:
            obj = json.loads(m.group(0))
        except Exception:
            return None
    if not isinstance(obj, dict) or "tool" not in obj:
        return None
    if not isinstance(obj.get("args", {}), dict):
        return None
    return obj


def words(s):
    toks = re.findall(r"[a-z0-9:@.]+", str(s).lower())
    keep = [t for t in toks if t not in STOP]
    return keep or toks


def f1(pred, gold):
    p, g = words(pred), words(gold)
    if not p and not g:
        return 1.0
    if not p or not g:
        return 0.0
    common = 0
    pool = list(g)
    for t in p:
        if t in pool:
            pool.remove(t)
            common += 1
    if common == 0:
        return 0.0
    prec, rec = common / len(p), common / len(g)
    return 2 * prec * rec / (prec + rec)


def norm(v):
    return str(v).strip().lower()


def judge(pred, gold_tool, gold_args):
    """Returns dict of booleans for one item."""
    r = {"valid": pred is not None, "tool": False, "slots": False, "text": False, "success": False}
    if pred is None or pred.get("tool") != gold_tool:
        return r
    r["tool"] = True
    args = pred.get("args", {}) or {}
    slots_ok = all(norm(args.get(k, "")) == norm(v) for k, v in gold_args.items() if k in STRUCTURED)
    text_ok = all(f1(args.get(k, ""), v) >= 0.5 for k, v in gold_args.items() if k in FREE_TEXT)
    r["slots"], r["text"] = slots_ok, text_ok
    r["success"] = slots_ok and text_ok
    return r


def summarise(rows):
    """rows: list of dicts with lang, noise, tool, judged (dict), latency (seconds or None)."""
    def pct(group, key):
        return round(100 * sum(g["judged"][key] for g in group) / len(group), 1) if group else None

    out = {"n": len(rows)}
    for key in ("valid", "tool", "slots", "text", "success"):
        out[key] = pct(rows, key)
    lat = [r["latency"] for r in rows if r.get("latency") is not None]
    if lat:
        lat.sort()
        out["latency_ms_median"] = round(1000 * statistics.median(lat))
        out["latency_ms_p90"] = round(1000 * lat[int(0.9 * (len(lat) - 1))])
    for dim in ("lang", "noise", "tool"):
        groups = defaultdict(list)
        for r in rows:
            groups[r[dim]].append(r)
        out["by_" + dim] = {k: {"n": len(v), "success": pct(v, "success"), "tool": pct(v, "tool")}
                            for k, v in sorted(groups.items())}
    return out


def table(results):
    """Markdown leaderboard from {model_name: summary}."""
    names = list(results)
    lines = ["| Model | Success | Right action | Valid JSON | English | Hinglish | Noisy ASR | Median ms |",
             "|---|---|---|---|---|---|---|---|"]
    for n in sorted(names, key=lambda k: -(results[k]["success"] or 0)):
        s = results[n]
        bl, bn = s.get("by_lang", {}), s.get("by_noise", {})
        lines.append("| {} | {} | {} | {} | {} | {} | {} | {} |".format(
            n, s["success"], s["tool"], s["valid"],
            bl.get("en", {}).get("success", "-"), bl.get("hi", {}).get("success", "-"),
            bn.get("asr", {}).get("success", "-"), s.get("latency_ms_median", "-")))
    return "\n".join(lines)
