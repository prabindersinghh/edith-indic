"""Run 2: train2/ data (adds native Hindi/Punjabi rows for the gaps Visualize found) and a stronger
LoRA recipe than run 1's platform default (run 1: lr 1e-5, 1 epoch -> win rate 0.598 after 1 iteration).

    python train_run2.py
"""
import json
import time

from dotenv import load_dotenv
from adaption import Adaption

load_dotenv(".env")
c = Adaption()


def log(kind, obj):
    d = obj.model_dump() if hasattr(obj, "model_dump") else obj
    open("runs.log", "a", encoding="utf-8").write(json.dumps({"t": time.strftime("%Y-%m-%d %H:%M:%S"), "kind": kind, "data": d}, default=str, ensure_ascii=False) + "\n")
    print(kind, json.dumps(d, default=str, ensure_ascii=False)[:1500], flush=True)


with open("train2/train_upload.jsonl", "w", encoding="utf-8") as f:
    for l in open("train2/train.jsonl", encoding="utf-8"):
        r = json.loads(l)
        f.write(json.dumps({"prompt": r["prompt"], "completion": r["completion"]}, ensure_ascii=False) + "\n")
up = c.datasets.upload_file("train2/train_upload.jsonl", name="edith-indic-train-v2-raw", processing_mode="raw",
                            column_mapping={"prompt": "prompt", "completion": "completion"})
log("upload_train2", up)
ds = up.dataset_id
while c.datasets.get_status(ds).status != "succeeded":
    time.sleep(10)
log("recommend2", c.autoscientist.recommend_hyperparams(dataset_id=ds, model="Qwen/Qwen3.5-2B"))
run = c.autoscientist.create(
    dataset_id=ds, model="Qwen/Qwen3.5-2B", training_method="instruction", max_iterations=3, target_win_rate=0.9,
    hyperparams={"training_type": "lora", "learning_rate": 2e-4, "n_epochs": 3, "lora_r": 32, "lora_alpha": 64,
                 "warmup_ratio": 0.05},
    idempotency_key="edith-indic-v2")
log("launch2", run)
