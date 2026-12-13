# EarBench-Voice

Exports from EDITH > Settings > Record EarBench-Voice (`earbench-voice.jsonl`), one file per
recording session. Each line is what a real person said through AirPods, as the iPhone's speech
recognition heard it, with the reference action.

    python bench.py --model out/gemma3 --name "EDITH-Tiny v2" --voice "earbench/voice/*.jsonl"

Only commit recordings from people who agreed to their transcripts being published.
