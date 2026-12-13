# EDITH-Indic results

Same prompt, greedy decoding, same scorer (`earbench/score.py`) for every model. Success = right action + exact structured slots (day, time, duration, action, who, missing, to) + free-text arguments with word-overlap F1 >= 0.5 against the English gold.

## EarBench-Indic v1 (100 hand-written Hindi / Punjabi commands)

| Model | Success | Right action | Valid JSON | Hindi (Devanagari) | Punjabi (Gurmukhi) | Punjabi (Roman) |
|---|---|---|---|---|---|---|
| **EDITH-Indic (run 2, AutoScientist)** | 94.0 | 97.0 | 100.0 | 97.4 | 89.2 | 96.0 |
| EDITH-Indic (run 1, AutoScientist default recipe) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| Qwen3.5-2B base (6-shot + action contract) | 47.0 | 73.0 | 99.0 | 52.6 | 40.5 | 48.0 |
| EDITH-Tiny v4 (in the app today, 270M) | 48.0 | 64.0 | 100.0 | 71.1 | 18.9 | 56.0 |

## EarBench v0 (156 English + Hinglish commands: does the model keep what EDITH already does?)

| Model | Success | Right action | English | Hinglish |
|---|---|---|---|---|
| **EDITH-Indic (run 2, AutoScientist)** | 92.9 | 97.4 | 92.5 | 94.0 |
| EDITH-Indic (run 1, AutoScientist default recipe) | 0.0 | 0.0 | 0.0 | 0.0 |
| Qwen3.5-2B base (6-shot + action contract) | 53.2 | 73.7 | 54.7 | 50.0 |
| EDITH-Tiny v4 (in the app today, 270M) | 83.3 | 96.2 | 84.9 | 80.0 |

## EarBench-Indic success by action

| Action | n | EDITH-Indic (run 2, AutoScientist) | EDITH-Indic (run 1, AutoScientist default recipe) | Qwen3.5-2B base (6-shot + action contract) | EDITH-Tiny v4 (in the app today, 270M) |
|---|---|---|---|---|---|
| bookmark | 3 | 100.0 | 0.0 | 66.7 | 66.7 |
| briefing | 2 | 100.0 | 0.0 | 50.0 | 100.0 |
| calendar_add | 8 | 100.0 | 0.0 | 0.0 | 12.5 |
| calendar_read | 10 | 100.0 | 0.0 | 50.0 | 40.0 |
| call_assistant | 4 | 100.0 | 0.0 | 100.0 | 100.0 |
| chat | 5 | 100.0 | 0.0 | 100.0 | 80.0 |
| clarify | 5 | 60.0 | 0.0 | 0.0 | 0.0 |
| drive_search | 5 | 100.0 | 0.0 | 40.0 | 60.0 |
| email_draft | 3 | 100.0 | 0.0 | 0.0 | 33.3 |
| gmail_search | 8 | 100.0 | 0.0 | 0.0 | 62.5 |
| memory_search | 3 | 100.0 | 0.0 | 0.0 | 66.7 |
| music | 9 | 100.0 | 0.0 | 88.9 | 77.8 |
| reminder_add | 11 | 81.8 | 0.0 | 45.5 | 18.2 |
| sleep | 2 | 100.0 | 0.0 | 100.0 | 0.0 |
| stop | 3 | 66.7 | 0.0 | 0.0 | 66.7 |
| web_search | 16 | 93.8 | 0.0 | 81.2 | 43.8 |
| whisper | 3 | 100.0 | 0.0 | 0.0 | 66.7 |

EDITH-Small (Qwen3-0.6B) is not in these tables: it was trained on a different interface (tools declared in the Qwen system prompt, Mobile Actions/BFCL schemas) and does not follow EDITH's 17-action prompt, so its score here (~0) measures the interface mismatch, not its ability.
