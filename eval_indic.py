"""Score any EDITH-style model on EarBench-Indic v1 (100 hand-written Hindi / Punjabi items) and
EarBench v0 (156 English + Hinglish items), with the same scorer and the same prompt for every model.

    python eval_indic.py --model <hf_dir_or_id> --name "EDITH-Indic" [--lora <adapter_dir>] [--fewshot]

Prompt = EDITH's fixed action prompt (schema.prompt) as one user turn in the model's own chat
template, greedy decoding, max 96 new tokens. --fewshot prepends the action contract and 6
examples, which is the fair way to run a base model that has never seen the contract.

Writes results/<name>.json (per-item predictions + summary).
"""
import argparse
import json
import os
import re
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from earbench.items import ITEMS as V0
from earbench.score import judge, summarise
from earbench_indic import ITEMS as INDIC
from schema import TOOLS, prompt

CONTRACT = ("You are EDITH's action router. Reply with exactly one JSON object {\"tool\": ..., \"args\": {...}} "
            "using English for every argument, whatever language the user speaks.\nActions: " +
            json.dumps(TOOLS, ensure_ascii=False) +
            "\nExamples:\nUser: remind me to buy milk -> {\"tool\":\"reminder_add\",\"args\":{\"title\":\"buy milk\",\"day\":\"\",\"time\":\"\"}}"
            "\nUser: kal ka schedule batao -> {\"tool\":\"calendar_read\",\"args\":{\"day\":\"tomorrow\"}}"
            "\nUser: weather in pune -> {\"tool\":\"web_search\",\"args\":{\"query\":\"weather in pune\"}}"
            "\nUser: next song -> {\"tool\":\"music\",\"args\":{\"action\":\"next\"}}"
            "\nUser: email rahul saying the demo is ready -> {\"tool\":\"email_draft\",\"args\":{\"to\":\"rahul\",\"subject\":\"Demo ready\",\"body\":\"The demo is ready.\"}}"
            "\nUser: how are you -> {\"tool\":\"chat\",\"args\":{}}\n")


def parse_any(text):
    """EDITH JSON action, also accepting Qwen <tool_call>{name,arguments}</tool_call> output."""
    if text is None:
        return None
    t = text.split("<|im_end|>")[0].split("<end_of_turn>")[0]
    t = re.sub(r"<think>.*?</think>", "", t, flags=re.S).strip()
    m = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", t, re.S)
    if m:
        try:
            o = json.loads(m.group(1))
            return {"tool": o.get("name"), "args": o.get("arguments", {}) or {}}
        except Exception:
            pass
    for cand in [t] + re.findall(r"\{.*\}", t, re.S):
        try:
            o = json.loads(cand)
        except Exception:
            continue
        if isinstance(o, dict) and "tool" in o and isinstance(o.get("args", {}), dict):
            return o
    return None


def build(tok, utt, fewshot):
    u = (CONTRACT + prompt(utt)) if fewshot else prompt(utt)
    msgs = [{"role": "user", "content": u}]
    kw = {}
    if "qwen" in (tok.name_or_path or "").lower() or "enable_thinking" in (tok.chat_template or ""):
        kw["enable_thinking"] = False
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--lora")
    ap.add_argument("--fewshot", action="store_true")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(a.model)
    # Gemma 3 overflows in fp16 and T4s have no bf16: keep small models in fp32 there.
    small_or_gemma = "gemma" in a.model.lower() or "tiny" in a.model.lower()
    dtype = torch.float16 if (dev == "cuda" and not small_or_gemma) else torch.float32
    try:
        model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=dtype).to(dev).eval()
    except Exception as e:   # Qwen3.5 ships as an image-text-to-text model; text-only use is fine
        print("causal load failed, trying image-text-to-text:", str(e)[:200])
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(a.model, torch_dtype=dtype).to(dev).eval()
    if a.lora:
        # AutoScientist trains Qwen3.5 as its image-text model, so adapter keys say
        # "model.language_model.layers.*"; the text-only model names them "model.layers.*".
        # Rename into a temp copy so every LoRA weight is actually applied (fail loudly if not).
        import shutil, tempfile
        from safetensors.torch import load_file, save_file
        from peft import PeftModel
        tmp = tempfile.mkdtemp()
        for f in os.listdir(a.lora):
            if f != "adapter_model.safetensors":
                shutil.copy(os.path.join(a.lora, f), tmp)
        sd = load_file(os.path.join(a.lora, "adapter_model.safetensors"))
        names = {n for n, _ in model.named_modules()}
        if not any(".language_model." in n for n in names):
            sd = {k.replace(".language_model.", "."): v for k, v in sd.items()}
        save_file(sd, os.path.join(tmp, "adapter_model.safetensors"))
        cfg = json.load(open(os.path.join(tmp, "adapter_config.json")))
        cfg.pop("exclude_modules", None)
        json.dump(cfg, open(os.path.join(tmp, "adapter_config.json"), "w"))
        before = {k: v.clone() for k, v in model.state_dict().items() if "layers.0.mlp.down_proj.weight" in k}
        model = PeftModel.from_pretrained(model, tmp).merge_and_unload().eval()
        after = {k: v for k, v in model.state_dict().items() if "layers.0.mlp.down_proj.weight" in k}
        changed = any(not torch.equal(before[k], after[k]) for k in before if k in after)
        print("LoRA applied and merged:", changed, flush=True)
        assert changed, "LoRA weights did not change the model - key mismatch"

    items = [("indic", u, l, n, t, g) for u, l, n, t, g in INDIC] + [("v0", u, l, n, t, g) for u, l, n, t, g in V0]
    if a.limit:
        items = items[:a.limit]
    rows = []
    for bench, utt, lang, noise, tool, gold in items:
        text = build(tok, utt, a.fewshot)
        ids = tok(text, return_tensors="pt").to(dev)
        t0 = time.time()
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=96, do_sample=False, pad_token_id=tok.eos_token_id)
        lat = time.time() - t0
        gen = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=False)
        pred = parse_any(gen)
        rows.append({"bench": bench, "utterance": utt, "lang": lang, "noise": noise, "tool": tool, "gold": gold,
                     "raw": gen[:300], "pred": pred, "judged": judge(pred, tool, gold), "latency": lat})

    summary = {b: summarise([r for r in rows if r["bench"] == b]) for b in ("indic", "v0")}
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"{a.name.replace(' ', '_').replace('/', '_')}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"name": a.name, "model": a.model, "lora": a.lora, "fewshot": a.fewshot, "device": dev,
                   "summary": summary, "rows": rows}, f, ensure_ascii=False, indent=1)
    for b, s in summary.items():
        print(b, "success", s["success"], "tool", s["tool"], "valid", s["valid"],
              {k: v["success"] for k, v in s["by_lang"].items()})
    print("saved", path)


if __name__ == "__main__":
    main()
