"""One Kaggle kernel per model, on CPU (no GPU queue). Each runs eval_indic.py and saves results/<name>.json.

    python make_eval_kernels.py <slug> <model_marker_or_hf_id> <name> [--fewshot] [--dataset owner/ds ...] [--lora-marker X]
"""
import json
import os
import subprocess
import sys

slug, model, name = sys.argv[1:4]
rest = sys.argv[4:]
fewshot = "--fewshot" in rest
datasets = ["prabindersingh/edith-indic-code"] + [rest[i + 1] for i, a in enumerate(rest) if a == "--dataset"]
gpu = "--gpu" in rest
d = os.path.join(os.path.dirname(__file__), "k_" + slug)
os.makedirs(d, exist_ok=True)
run = f'''import glob, os, shutil, subprocess
def sh(c):
    print(">>", c, flush=True); subprocess.run(c, shell=True, check=False)
code = os.path.dirname(glob.glob("/kaggle/input/**/eval_indic.py", recursive=True)[0])
shutil.copytree(code, "/kaggle/working/code", dirs_exist_ok=True)
os.chdir("/kaggle/working/code")
sh("pip -q install -U 'transformers>=4.57' accelerate peft 2>&1 | tail -1")
model = {model!r}
if model.startswith("marker:"):
    mk = model.split(":", 1)[1]
    for cfg in glob.glob("/kaggle/input/**/config.json", recursive=True):
        if mk in open(cfg).read():
            model = os.path.dirname(cfg); break
lora = ""
ad = glob.glob("/kaggle/input/**/adapter_config.json", recursive=True)
if ad:
    lora = "--lora " + os.path.dirname(ad[0])
sh(f"python eval_indic.py --model {{model}} --name {name} {"--fewshot" if fewshot else ""} {{lora}} --out /kaggle/working/results")
'''
open(os.path.join(d, "run.py"), "w").write(run)
json.dump({"id": f"prabindersingh/edith-eval-{slug}", "title": f"edith-eval-{slug}", "code_file": "run.py",
           "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": gpu,
           "enable_internet": True, "dataset_sources": datasets, "competition_sources": [], "kernel_sources": []},
          open(os.path.join(d, "kernel-metadata.json"), "w"), indent=1)
print(subprocess.run([sys.executable, "-m", "kaggle", "kernels", "push", "-p", d], capture_output=True, text=True).stdout[-300:])
