"""Train EDITH-Indic with Adaption AutoScientist on Qwen/Qwen3.5-2B.

    python train_autoscientist.py upload            # train/train.jsonl -> Adaption dataset (prompt, completion)
    python train_autoscientist.py recommend <ds>    # hyperparameters AutoScientist derives (no launch)
    python train_autoscientist.py launch <ds>       # start the AutoScientist loop
    python train_autoscientist.py status <run>
    python train_autoscientist.py download <run>    # fetch the trained weights/adapter
"""
import json
import os
import sys
import time

from dotenv import load_dotenv
from adaption import Adaption

load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))
c = Adaption()
MODEL = "Qwen/Qwen3.5-2B"


def log(kind, obj):
    d = obj.model_dump() if hasattr(obj, "model_dump") else obj
    with open("runs.log", "a", encoding="utf-8") as f:
        f.write(json.dumps({"t": time.strftime("%Y-%m-%d %H:%M:%S"), "kind": kind, "data": d}, ensure_ascii=False, default=str) + "\n")
    print(json.dumps(d, ensure_ascii=False, indent=1, default=str)[:5000])


cmd, args = sys.argv[1], sys.argv[2:]
if cmd == "upload":
    with open("train/train_upload.jsonl", "w", encoding="utf-8") as f:
        for l in open("train/train.jsonl", encoding="utf-8"):
            r = json.loads(l)
            f.write(json.dumps({"prompt": r["prompt"], "completion": r["completion"], "lang": r["lang"]}, ensure_ascii=False) + "\n")
    log("upload_train", c.datasets.upload_file("train/train_upload.jsonl", name="edith-indic-train-v1-raw2", processing_mode="raw", column_mapping={"prompt": "prompt", "completion": "completion"}))
elif cmd == "recommend":
    log("recommend", c.autoscientist.recommend_hyperparams(dataset_id=args[0], model=MODEL))
elif cmd == "launch":
    log("launch", c.autoscientist.create(
        dataset_id=args[0], model=MODEL, training_method="instruction",
        max_iterations=3, target_win_rate=0.9, idempotency_key="edith-indic-v1"))
elif cmd == "status":
    log("status", c.autoscientist.get(args[0]))
elif cmd == "download":
    r = c.autoscientist.download(args[0])
    log("download", r)
else:
    raise SystemExit(__doc__)
