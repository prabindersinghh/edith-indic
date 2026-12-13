import glob, os, shutil, subprocess
def sh(c):
    print(">>", c, flush=True); subprocess.run(c, shell=True, check=False)
code = os.path.dirname(glob.glob("/kaggle/input/**/eval_indic.py", recursive=True)[0])
shutil.copytree(code, "/kaggle/working/code", dirs_exist_ok=True)
os.chdir("/kaggle/working/code")
sh("pip -q install -U 'transformers>=4.57' accelerate peft 2>&1 | tail -1")
model = 'Qwen/Qwen3.5-2B'
if model.startswith("marker:"):
    mk = model.split(":", 1)[1]
    for cfg in glob.glob("/kaggle/input/**/config.json", recursive=True):
        if mk in open(cfg).read():
            model = os.path.dirname(cfg); break
lora = ""
ad = glob.glob("/kaggle/input/**/adapter_config.json", recursive=True)
if ad:
    lora = "--lora " + os.path.dirname(ad[0])
sh(f"python eval_indic.py --model {model} --name Qwen3.5-2B_base_fewshot --fewshot {lora} --out /kaggle/working/results")
