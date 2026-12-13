<p align="center">
  <img src="assets/banner.png" alt="EDITH-Indic: speak Hindi or Punjabi, your earbuds act" width="100%">
</p>

<p align="center">
  <a href="https://huggingface.co/prabindersinghh/EDITH-Indic-2B"><img alt="Hugging Face model" src="https://img.shields.io/badge/%F0%9F%A4%97%20Model-EDITH--Indic--2B-FFD21E"></a>
  <a href="https://huggingface.co/datasets/prabindersinghh/edith-indic-actions"><img alt="Hugging Face dataset" src="https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-edith--indic--actions-FFD21E"></a>
  <a href="https://www.kaggle.com/models/prabindersingh/edith-indic-2b"><img alt="Kaggle model" src="https://img.shields.io/badge/Kaggle-Model-20BEFF?logo=kaggle&logoColor=white"></a>
  <a href="https://www.kaggle.com/datasets/prabindersingh/edith-indic-actions"><img alt="Kaggle dataset" src="https://img.shields.io/badge/Kaggle-Dataset-20BEFF?logo=kaggle&logoColor=white"></a>
  <img alt="Licence" src="https://img.shields.io/badge/licence-Apache--2.0-2DD4BF">
  <img alt="Built with Adaption" src="https://img.shields.io/badge/built%20with-Adaption-8EA2FF">
</p>

# EDITH-Indic

**Speak Hindi or Punjabi to your earbuds, and the right thing happens.**

EDITH-Indic is the action model for [EDITH](https://github.com/prabindersinghh/edith-airpods), an open-source app that turns
AirPods Pro into a hands-free assistant. It takes one spoken command, in **Hindi (Devanagari), Punjabi (Gurmukhi),
Romanised Punjabi, Hinglish or English**, and returns exactly one JSON action from EDITH's 17-action contract:
calendar, reminders, Gmail, Drive, web search, music, memory, briefings and so on.

Arguments always come back in normalised English (`"day": "tomorrow"`, `"time": "18:00"`, `"query": "weather in ludhiana tomorrow"`),
so the app's tools get the same input whatever language the user speaks.

It is a LoRA fine-tune of **Qwen3.5-2B**, built end to end on [Adaption](https://adaptionlabs.ai) for the
Adaptive Intelligence Challenge: **Adaptive Data** for the Hindi and Punjabi data, **Visualize** to find what the data was
missing, and **AutoScientist** to train it.

## Results

Every model below gets the same prompt, greedy decoding and the same scorer
([`earbench/score.py`](earbench/score.py)). A command counts as a success only if the action is right, every structured
slot (day, time, duration, action, recipient) is exact, and free-text arguments match the reference (word-overlap F1 ≥ 0.5).

### EarBench-Indic v1: 100 hand-written Hindi and Punjabi commands

| Model | Success | Right action | Hindi (Devanagari) | Punjabi (Gurmukhi) | Punjabi (Roman) |
|---|---:|---:|---:|---:|---:|
| **EDITH-Indic (this model)** | **94.0** | **97.0** | **97.4** | **89.2** | **96.0** |
| Qwen3.5-2B base, with the action contract and 6 examples | 47.0 | 73.0 | 52.6 | 40.5 | 48.0 |
| EDITH-Tiny v4, the model in the EDITH app today (270M) | 48.0 | 64.0 | 71.1 | 18.9 | 56.0 |

### EarBench v0: 156 English and Hinglish commands (does it keep what EDITH already does?)

| Model | Success | Right action | English | Hinglish |
|---|---:|---:|---:|---:|
| **EDITH-Indic (this model)** | **92.9** | **97.4** | **92.5** | **94.0** |
| Qwen3.5-2B base, 6-shot | 53.2 | 73.7 | 54.7 | 50.0 |
| EDITH-Tiny v4 (in the app today) | 83.3 | 96.2 | 84.9 | 80.0 |

Per-action tables, every prediction and the raw outputs are in [`results/`](results/). In short: **+46 points** over the
base model on Hindi and Punjabi, **Gurmukhi Punjabi from 18.9% to 89.2%** against the model EDITH ships today, and
English/Hinglish up from 83.3% to 92.9% instead of down.

AutoScientist's own held-out evaluation agrees: the final run reached a **91.0% win rate** against the base model.

## Try it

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

edith("कल शाम 6 बजे राहुल के साथ मीटिंग रख दो")
# {"tool": "calendar_add", "args": {"title": "meeting with rahul", "day": "tomorrow", "time": "18:00", "duration_min": 30}}
edith("ludhiana vich kal mausam kiddan da rahu")
# {"tool": "web_search", "args": {"query": "weather in ludhiana tomorrow"}}
```

The LoRA adapter on its own is in [`adapter/`](https://huggingface.co/prabindersinghh/EDITH-Indic-2B/tree/main/adapter)
on the model repo, for anyone who wants to stack it on `Qwen/Qwen3.5-2B` themselves.

## How it was built

```mermaid
flowchart LR
    A["3,032 English seed commands<br/>from EDITH's generator<br/>+ gold JSON actions"] --> B["Adaption Adaptive Data<br/>translate → Hindi + Punjabi<br/>blueprint: natural spoken style"]
    B --> C["Restore every gold action by id<br/>script filter · decontaminate"]
    D["Roman Punjabi + Hinglish/English<br/>rows from code"] --> C
    C --> E["Adaption Visualize<br/>music, sleep, Punjabi calendar<br/>under-represented"]
    E --> F["+1,191 native Hindi/Gurmukhi rows<br/>for exactly those gaps"]
    F --> G["Adaption AutoScientist<br/>Qwen3.5-2B · LoRA r32"]
    G --> H["EarBench-Indic + v0<br/>same harness for every model"]
```

1. **Seeds.** 3,032 clean English commands and their exact actions, generated by EDITH's own code
   ([`generate.py`](generate.py), [`make_seeds.py`](make_seeds.py)).
2. **Adaptive Data.** One run translated every seed into Hindi and Punjabi under a blueprint that asks for commands the
   way a native speaker would say them to a phone. The platform also rewrote 931 of the JSON actions (it translated
   `"tomorrow"` into `"कल"`, for example), so [`assemble.py`](assemble.py) never trusts a translated action: it restores
   the gold action by row id, drops rows in a foreign script, and removes anything that appears in either benchmark.
3. **Visualize.** Asked for the action mix per script, Adaption's Visualize showed music, sleep and Punjabi
   calendar-add commands were under-represented in the Hindi and Punjabi rows ([screenshot](assets/adaption_visualize.jpg)).
   [`native_rows.py`](native_rows.py) adds 1,191 native rows aimed at exactly those gaps.
4. **AutoScientist.** Run 1 used the platform's default recipe (LoRA, learning rate 1e-5, 1 epoch): win rate 59.8%,
   and on our benchmark it had not learned the output format at all (0%). Run 2 used the gap-filled data and a
   stronger recipe (LoRA r32, learning rate 2e-4, 3 epochs): **91.0% win rate, 94.0% on EarBench-Indic.**

| | Rows |
|---|---:|
| Hindi (Devanagari) | 1,470 |
| Punjabi (Gurmukhi) | 1,506 |
| Punjabi (Roman) | 2,500 |
| English | 3,101 |
| Hinglish | 998 |
| **Train / validation** | **9,192 / 383** |

## Evaluation, honestly

* **EarBench-Indic v1** ([`earbench_indic.py`](earbench_indic.py)) is 100 commands written by hand on 12 Dec 2026 and
  frozen before any Indic training data existed: 38 Hindi, 37 Gurmukhi Punjabi, 25 Roman Punjabi, including ASR-style noise.
* No benchmark sentence is in training. Exact matches are removed after normalisation. Some very short commands
  ("next song", "stop") are near-paraphrases of training rows by nature; per-action scores are published so this can be judged.
* The base model is given a fair chance: the full action contract and six worked examples in its prompt.
* EarBench-Indic is small and written by one native speaker. It measures whether the model understands real Hindi and
  Punjabi phrasing that no generator produced; it is not a claim about every dialect.
* **What it still gets wrong** (6 of 100): a missing recipient sometimes becomes a guessed one instead of `clarify`;
  "ਦਸ ਵਜੇ" (ten o'clock) once became 21:00; "ਬੱਸ ਕਰੋ" (that's enough) once became `music`. All are in
  [`results/`](results/).
* EDITH-Small (Qwen3-0.6B) is not in the tables: it was trained on a different interface (tools declared in the Qwen system
  prompt) and does not follow this prompt, so a score here would measure the mismatch, not the model.
* Speed: these numbers were produced on a CPU, not a phone. On-device latency for the 4-bit MLX build is still to be measured.

## Reproduce

```bash
pip install adaption python-dotenv
python make_seeds.py --en 3000 --rom 2500 --mix 3300 --out seeds   # seeds
python assemble.py prep && python launch_adapt.py <dataset_id>       # Adaptive Data: hi + pa
python native_rows.py --n 2400                                       # gap-filling rows
OUT=train2 python assemble.py build seeds/adapted.jsonl              # final train / val
python train_run2.py                                                 # AutoScientist on Qwen3.5-2B
python eval_indic.py --model Qwen/Qwen3.5-2B --lora <adapter> --name EDITH-Indic
python summarize.py                                                  # results/SUMMARY.md
```

## Repository

| Path | What |
|---|---|
| `schema.py` | The 17-action contract and the exact prompt |
| `earbench_indic.py`, `earbench/` | EarBench-Indic v1, EarBench v0 and the scorer |
| `generate.py`, `make_seeds.py`, `native_rows.py` | Data generators |
| `assemble.py`, `launch_adapt.py` | Adaptive Data run, gold-action restore, decontamination |
| `train_autoscientist.py`, `train_run2.py` | AutoScientist runs 1 and 2 |
| `eval_indic.py`, `summarize.py`, `kaggle/` | One harness for every model, run on Kaggle |
| `dequant_mlx.py` | Recovers the shipped EDITH-Tiny v4 from its MLX build so it can be scored |
| `data/` | Training and validation sets, data report |
| `results/` | Every prediction from every model, plus `SUMMARY.md` |

## Licence

Code, data and adapter: Apache-2.0. The merged model inherits the Qwen3.5-2B licence (Apache-2.0).

Built by [Prabinder Singh](https://github.com/prabindersinghh) for the Adaption Adaptive Intelligence Challenge, December 2026.
