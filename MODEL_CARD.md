---
license: apache-2.0
base_model: Qwen/Qwen3.5-2B
language: [hi, pa, en]
library_name: transformers
pipeline_tag: text-generation
tags: [function-calling, voice-assistant, on-device, hindi, punjabi, gurmukhi, devanagari, hinglish, lora, adaption, autoscientist, edith]
datasets: [prabindersinghh/edith-indic-actions]
model-index:
  - name: EDITH-Indic-2B
    results:
      - task: {type: text-generation, name: Spoken command to app action}
        dataset: {name: EarBench-Indic v1 (Hindi + Punjabi, 100 hand-written), type: prabindersinghh/edith-indic-actions, split: test}
        metrics:
          - {type: accuracy, name: Task success, value: 94.0}
          - {type: accuracy, name: Right action, value: 97.0}
      - task: {type: text-generation, name: Spoken command to app action}
        dataset: {name: EarBench v0 (English + Hinglish, 156 hand-written), type: custom}
        metrics:
          - {type: accuracy, name: Task success, value: 92.9}
---

<p align="center"><img src="assets/banner.png" alt="EDITH-Indic" width="100%"></p>

# EDITH-Indic-2B

**Speak Hindi or Punjabi to your earbuds; EDITH does the right thing.**

The action model for [EDITH](https://github.com/prabindersinghh/edith-airpods), the open-source AirPods Pro assistant.
One spoken command in Hindi (Devanagari), Punjabi (Gurmukhi or Roman script), Hinglish or English goes in, and exactly
one JSON action from EDITH's 17-action contract comes out, with arguments in normalised English.

LoRA fine-tune of `Qwen/Qwen3.5-2B`, trained with **Adaption AutoScientist** on data built with **Adaption Adaptive Data**
and checked with **Adaption Visualize**. This repo holds the merged weights; the LoRA adapter alone is in [`adapter/`](adapter/).
Code, data pipeline and every prediction: [github.com/prabindersinghh/edith-indic](https://github.com/prabindersinghh/edith-indic).

## Results

Same prompt, greedy decoding and scorer for every model. Success = right action, exact structured slots
(day, time, duration, action, recipient) and free-text arguments matching the reference (word-overlap F1 ≥ 0.5).

**EarBench-Indic v1** (100 hand-written commands, frozen before training data existed)

| Model | Success | Right action | Hindi | Punjabi (Gurmukhi) | Punjabi (Roman) |
|---|---:|---:|---:|---:|---:|
| **EDITH-Indic-2B** | **94.0** | **97.0** | **97.4** | **89.2** | **96.0** |
| Qwen3.5-2B base (action contract + 6 examples) | 47.0 | 73.0 | 52.6 | 40.5 | 48.0 |
| EDITH-Tiny v4, in the EDITH app today (270M) | 48.0 | 64.0 | 71.1 | 18.9 | 56.0 |

**EarBench v0** (156 English + Hinglish commands)

| Model | Success | English | Hinglish |
|---|---:|---:|---:|
| **EDITH-Indic-2B** | **92.9** | **92.5** | **94.0** |
| Qwen3.5-2B base, 6-shot | 53.2 | 54.7 | 50.0 |
| EDITH-Tiny v4 | 83.3 | 84.9 | 80.0 |

AutoScientist's held-out evaluation: **91.0% win rate** against the base model.

## Usage

```python
import json
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "prabindersinghh/EDITH-Indic-2B"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo, dtype="auto", device_map="auto")

def edith(utterance):
    prompt = f"EDITH action. Reply with one JSON action only.\nUser: {utterance}"
    text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)
    ids = tok(text, return_tensors="pt").to(model.device)
    out = model.generate(**ids, max_new_tokens=96, do_sample=False)
    return json.loads(tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True))

edith("ਕੱਲ੍ਹ ਸ਼ਾਮ ਸੱਤ ਵਜੇ ਹਰਪ੍ਰੀਤ ਨਾਲ ਮੀਟਿੰਗ ਰੱਖ ਦਿਓ")
# {"tool": "calendar_add", "args": {"title": "meeting with harpreet", "day": "tomorrow", "time": "19:00", "duration_min": 30}}
```

Actions: `web_search`, `calendar_read`, `calendar_add`, `reminder_add`, `gmail_search`, `email_draft`, `drive_search`,
`memory_search`, `music`, `call_assistant`, `whisper`, `bookmark`, `briefing`, `sleep`, `stop`, `chat`, `clarify`
(full contract in [`schema.py`](https://github.com/prabindersinghh/edith-indic/blob/main/schema.py)).

## Training

| | |
|---|---|
| Base | `Qwen/Qwen3.5-2B` |
| Method | LoRA r32, alpha 64, all linear layers of the language model; Adaption AutoScientist |
| Recipe | learning rate 2e-4, 3 epochs, cosine, warmup 5% |
| Data | 9,192 rows: Hindi 1,470 · Gurmukhi 1,506 · Roman Punjabi 2,500 · English 3,101 · Hinglish 998 ([dataset](https://huggingface.co/datasets/prabindersinghh/edith-indic-actions)) |

An earlier run with the platform's default recipe (learning rate 1e-5, 1 epoch) reached a 59.8% win rate and 0% on
EarBench-Indic: it had not learned the output format. Both runs are published in the GitHub repo.

## Limitations

* EarBench-Indic is 100 commands written by one native speaker; it is not a claim about every dialect.
* Some very short commands ("next song", "stop") are near-paraphrases of training rows by nature; exact matches were removed.
* Remaining errors: a missing recipient is sometimes guessed instead of asking (`clarify`); one spoken hour was mis-read.
* Scores were measured on CPU in fp32. On-phone latency for a 4-bit MLX build has not been measured yet.
* Arguments are normalised to English by design; an email dictated in Hindi is drafted in English.

## Citation

```bibtex
@misc{edith_indic_2026,
  title  = {EDITH-Indic: Hindi and Punjabi spoken commands to app actions for an earbud assistant},
  author = {Singh, Prabinder},
  year   = {2026},
  url    = {https://huggingface.co/prabindersinghh/EDITH-Indic-2B}
}
```
