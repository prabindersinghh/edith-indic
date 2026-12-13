"""EDITH-Indic on Adaption: probe the platform, upload seeds, translate, train.

    python adaption_pipeline.py probe                 # models, credits-free checks
    python adaption_pipeline.py upload <jsonl> <name> # upload a file -> dataset id
    python adaption_pipeline.py estimate-translate <dataset_id> <rate> hi pa
    python adaption_pipeline.py translate <dataset_id> <rate> hi pa
    python adaption_pipeline.py status <dataset_id>
    python adaption_pipeline.py download <dataset_id> <out.jsonl>

Every paid call is run with estimate=True first. State is appended to runs.log.
"""
import json
import os
import sys
import time

from dotenv import load_dotenv
from adaption import Adaption

load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))
c = Adaption()
LOG = os.path.join(os.path.dirname(__file__), "runs.log")


def log(kind, obj):
    rec = {"t": time.strftime("%Y-%m-%d %H:%M:%S"), "kind": kind,
           "data": obj.model_dump() if hasattr(obj, "model_dump") else obj}
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
    print(json.dumps(rec["data"], ensure_ascii=False, indent=1, default=str)[:4000])


def main():
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "probe":
        log("models", c.autoscientist.list_models())
        try:
            log("training_models", c.training_models.list())
        except Exception as e:
            print("training_models:", e)
        log("datasets", c.datasets.list())
    elif cmd == "upload":
        path, name = args
        r = c.datasets.upload_file(path, name=name)
        log("upload", r)
    elif cmd in ("estimate-translate", "translate"):
        ds, rate, langs = args[0], float(args[1]), args[2:]
        r = c.datasets.translate(ds, sample_rate=rate, languages=langs, estimate=(cmd == "estimate-translate"))
        log(cmd, r)
    elif cmd == "status":
        log("status", c.datasets.get_status(args[0]))
    elif cmd == "get":
        log("get", c.datasets.get(args[0]))
    elif cmd == "download":
        ds, out = args
        r = c.datasets.download(ds, file_format="jsonl") if True else None
        data = r.read() if hasattr(r, "read") else (r.content if hasattr(r, "content") else r)
        with open(out, "wb") as f:
            f.write(data if isinstance(data, (bytes, bytearray)) else str(data).encode())
        print("saved", out)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
