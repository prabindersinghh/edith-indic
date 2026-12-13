"""Launch the one Adaptive Data run: English seeds -> + Hindi (Devanagari) + Punjabi (Gurmukhi).
Retries on the platform's launch rate limit, then polls until the run finishes and downloads it.

    python launch_adapt.py <dataset_id>
"""
import json
import re
import sys
import time

from dotenv import load_dotenv
from adaption import Adaption, RateLimitError

load_dotenv(".env")
c = Adaption()
D = sys.argv[1]
BLUEPRINT = ("Each row is a short spoken voice command for EDITH, an earbud assistant, paired with the app action it maps to. "
             "Keep the completion exactly as given: one JSON action, same tool, same keys, same values, English arguments, "
             "no extra text. When writing the command in another language, write it the way a native speaker would say it "
             "out loud to a phone assistant: natural, everyday and conversational, keeping names, places, products and "
             "numbers recognisable.")


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


while True:
    try:
        r = c.datasets.adapt(
            D, column_mapping={"prompt": "prompt", "completion": "completion", "context": ["id"]},
            recipe_specification={"recipes": {"prompt_rephrase": False, "deduplication": False, "reasoning_traces": False}},
            brand_controls={"length": "minimal", "blueprint": BLUEPRINT},
            translate={"languages": ["hi", "pa"], "sample_rate": 1.0},
            job_specification={"idempotency_key": "edith-indic-adapt-v1"})
        say("LAUNCHED", json.dumps(r.model_dump(), default=str))
        open("runs.log", "a", encoding="utf-8").write(json.dumps({"kind": "adapt_launch", "data": r.model_dump()}, default=str) + "\n")
        break
    except RateLimitError as e:
        m = re.search(r"Retry after (\d+)", str(e))
        wait = int(m.group(1)) + 30 if m else 300
        say("rate limited, waiting", wait, "s")
        time.sleep(wait)

while True:
    s = c.datasets.get_status(D)
    say("status", s.status, json.dumps(s.progress, default=str)[:200] if s.progress else "")
    if s.status in ("succeeded", "failed", "cancelled", "completed", "error"):
        break
    time.sleep(60)

open("runs.log", "a", encoding="utf-8").write(json.dumps({"kind": "adapt_done", "data": s.model_dump()}, default=str) + "\n")
if s.status in ("succeeded", "completed"):
    resp = c.datasets.download(D, file_format="jsonl")
    data = resp.read() if hasattr(resp, "read") else getattr(resp, "content", resp)
    open("seeds/adapted.jsonl", "wb").write(data if isinstance(data, (bytes, bytearray)) else str(data).encode())
    say("DOWNLOADED seeds/adapted.jsonl")
