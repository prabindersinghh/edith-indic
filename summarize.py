"""results/SUMMARY.md from every results/k_*/results/*.json (same harness, same items for all models)."""
import glob
import json
from collections import defaultdict

ORDER = ["EDITH-Indic_run2", "EDITH-Indic_run1", "Qwen3.5-2B_base_fewshot", "EDITH-Tiny_v4_in_app"]
LABEL = {"EDITH-Indic_run2": "**EDITH-Indic (run 2, AutoScientist)**", "EDITH-Indic_run1": "EDITH-Indic (run 1, AutoScientist default recipe)",
         "Qwen3.5-2B_base_fewshot": "Qwen3.5-2B base (6-shot + action contract)", "EDITH-Tiny_v4_in_app": "EDITH-Tiny v4 (in the app today, 270M)"}
res = {}
for f in glob.glob("results/k_*/results/*.json"):
    d = json.load(open(f, encoding="utf-8"))
    res[d["name"]] = d
names = [n for n in ORDER if n in res]


def cell(s, k):
    return "-" if s is None else f"{s.get(k, '-')}"


L = ["# EDITH-Indic results", "",
     "Same prompt, greedy decoding, same scorer (`earbench/score.py`) for every model. Success = right action + exact structured slots "
     "(day, time, duration, action, who, missing, to) + free-text arguments with word-overlap F1 >= 0.5 against the English gold.", "",
     "## EarBench-Indic v1 (100 hand-written Hindi / Punjabi commands)", "",
     "| Model | Success | Right action | Valid JSON | Hindi (Devanagari) | Punjabi (Gurmukhi) | Punjabi (Roman) |", "|---|---|---|---|---|---|---|"]
for n in names:
    s = res[n]["summary"]["indic"]
    bl = s["by_lang"]
    L.append(f"| {LABEL[n]} | {s['success']} | {s['tool']} | {s['valid']} | {bl.get('hi_deva', {}).get('success', '-')} | "
             f"{bl.get('pa_guru', {}).get('success', '-')} | {bl.get('pa_rom', {}).get('success', '-')} |")
L += ["", "## EarBench v0 (156 English + Hinglish commands: does the model keep what EDITH already does?)", "",
      "| Model | Success | Right action | English | Hinglish |", "|---|---|---|---|---|"]
for n in names:
    s = res[n]["summary"]["v0"]
    bl = s["by_lang"]
    L.append(f"| {LABEL[n]} | {s['success']} | {s['tool']} | {bl.get('en', {}).get('success', '-')} | {bl.get('hi', {}).get('success', '-')} |")
L += ["", "## EarBench-Indic success by action", "", "| Action | n | " + " | ".join(LABEL[n].strip('*') for n in names) + " |",
      "|---|---|" + "---|" * len(names)]
tools = sorted(res[names[0]]["summary"]["indic"]["by_tool"])
for t in tools:
    n_items = res[names[0]]["summary"]["indic"]["by_tool"][t]["n"]
    L.append(f"| {t} | {n_items} | " + " | ".join(str(res[n]["summary"]["indic"]["by_tool"].get(t, {}).get("success", "-")) for n in names) + " |")
L += ["", "EDITH-Small (Qwen3-0.6B) is not in these tables: it was trained on a different interface (tools declared in the Qwen "
      "system prompt, Mobile Actions/BFCL schemas) and does not follow EDITH's 17-action prompt, so its score here (~0) measures "
      "the interface mismatch, not its ability."]
open("results/SUMMARY.md", "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
