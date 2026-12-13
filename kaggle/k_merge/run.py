# Merge the AutoScientist LoRA (run 2) into Qwen/Qwen3.5-2B and save full bf16 weights.
import glob, os, subprocess, json
subprocess.run("pip -q install -U 'transformers>=4.57' accelerate peft 2>&1 | tail -1", shell=True)
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor
from peft import PeftModel
ad = os.path.dirname(glob.glob("/kaggle/input/**/adapter_config.json", recursive=True)[0])
cfg = json.load(open(f"{ad}/adapter_config.json")); cfg.pop("exclude_modules", None)
os.makedirs("/tmp/ad", exist_ok=True)
for f in os.listdir(ad):
    if f != "adapter_config.json": os.system(f"cp '{ad}/{f}' /tmp/ad/")
json.dump(cfg, open("/tmp/ad/adapter_config.json", "w"))
base = AutoModelForImageTextToText.from_pretrained("Qwen/Qwen3.5-2B", dtype=torch.bfloat16)
w0 = base.model.language_model.layers[0].mlp.down_proj.weight.clone()
m = PeftModel.from_pretrained(base, "/tmp/ad").merge_and_unload()
print("merged, weights changed:", not torch.equal(w0, m.model.language_model.layers[0].mlp.down_proj.weight), flush=True)
out = "/kaggle/working/EDITH-Indic-2B"
m.save_pretrained(out, safe_serialization=True, max_shard_size="2GB")
AutoProcessor.from_pretrained("Qwen/Qwen3.5-2B").save_pretrained(out)
for f in ("chat_template.jinja",):
    if os.path.exists(f"{ad}/{f}"): os.system(f"cp '{ad}/{f}' {out}/")
print(os.listdir(out))
