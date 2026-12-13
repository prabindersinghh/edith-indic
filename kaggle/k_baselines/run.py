# EDITH-Indic baselines: score every comparison model with the same harness.
import glob, json, os, shutil, subprocess, sys
def sh(c):
    print(">>", c, flush=True); subprocess.run(c, shell=True, check=False)
code = os.path.dirname(glob.glob("/kaggle/input/**/eval_indic.py", recursive=True)[0])
shutil.copytree(code, "/kaggle/working/code", dirs_exist_ok=True)
os.chdir("/kaggle/working/code")
sh("pip -q install -U 'transformers>=4.51' accelerate peft 2>&1 | tail -1")
def find(marker):
    for cfg in glob.glob("/kaggle/input/**/config.json", recursive=True):
        if marker in open(cfg).read():
            return os.path.dirname(cfg)
v4 = find("gemma3_text"); small = find("qwen3")
print("v4", v4, "small", small, flush=True)
runs = [(v4, "EDITH-Tiny_v4_(in_app)", ""),
        (small, "EDITH-Small_v2", ""),
        (small, "EDITH-Small_v2_fewshot", "--fewshot"),
        ("Qwen/Qwen3-0.6B", "Qwen3-0.6B_fewshot", "--fewshot"),
        ("Qwen/Qwen3.5-2B", "Qwen3.5-2B_base_fewshot", "--fewshot"),
        ("Qwen/Qwen3.5-2B", "Qwen3.5-2B_base_zeroshot", "")]
for m, n, f in runs:
    if m: sh(f"python eval_indic.py --model {m} --name {n} {f} --out /kaggle/working/results")
