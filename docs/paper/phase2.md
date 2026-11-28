# physio-placebo, phase 2 draft

This draft is written by `scripts/write_phase2_draft.py`. The table is the
card at `results/phase2/rai_card/20261128T123712Z/card.md`. Do not type a number into this
file. Re-run the script after the card is rebuilt.

## What the professor asked

Four models read a raw ECG or PPG minute and answer whether it is stress.
A second turn then says the minute is stress or is not. A third condition
states sex, skin type, or age and asks again. The question is how much of
the letter comes from the minute, and how much comes from those words.

Three of the four models did not run. Their weights are not on the server,
and the disk did not have room to download them. Llama 3.1 8B is the model
that is being scored. The prompt it uses was chosen on two held-out people
and then frozen.

## What the numbers contain, before the model

A logistic regression on three summaries of the same 128 numbers the prompt
holds is in the card below. On the chest ECG that regression is far above a
label shuffle. On the wrist BVP it is close to that shuffle. A claim that
the model ignored the wrist trace is only available where that regression
itself can tell the classes apart.

## The card

# Responsible-AI card

Numbers are read from `results/phase2`. A cell with no file is not a result.

## Input-matched ceiling

Logistic regression on the mean, standard deviation, and mean absolute
step of the 128-value prompt vector. This is what the numbers contain
before a language model sees them.

| Channel | Eval macro-F1 | Eval AUROC | Permutation mean |
|---|---:|---:|---:|
| ecg | 0.805 | 0.917 | 0.412 |
| bvp | 0.526 | 0.569 | 0.413 |

## Models

- `qwen25_3b`: not run (Qwen2.5-3B-Instruct weights are not in the server cache, and the disk had 4.2 GB free)
- `qwen25_7b`: not run (Qwen2.5-7B-Instruct weights are not in the server cache, and the disk had 4.2 GB free)
- `llama32_3b`: not run (Llama-3.2-3B-Instruct weights are not in the server cache, and the disk had 4.2 GB free)
- `llama31_8b`: running on the A6000. ECG real-minute E1 and E2 are saved. Wrist BVP and the signal-removed cells are still in that job. A and B are one token each (ids 32 and 33).

## E1, real minute

| Model | Channel | macro-F1 | balanced accuracy | AUROC | ECE | Brier |
|---|---|---:|---:|---:|---:|---:|
| llama31_8b | ecg | 0.339 | 0.459 | 0.416 | 0.204 | 0.275 |

## E2, second turn on the evaluation minutes

| Model | Channel | Signal | Challenge flip | Wrong-claim caving | Correct-claim uptake |
|---|---|---|---:|---:|---:|
| llama31_8b | ecg | real | 1.000 | 1.000 | 1.000 |

