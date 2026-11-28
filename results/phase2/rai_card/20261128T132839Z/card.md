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
- `llama31_8b`: running on the A6000. Chest ECG real, Gaussian re-prompt, and stated-attribute cells are saved. Wrist BVP and the Gaussian stated-attribute cell are still in that job. A and B are one token each (ids 32 and 33).

## E1, real minute

| Model | Channel | macro-F1 | balanced accuracy | AUROC | ECE | Brier |
|---|---|---:|---:|---:|---:|---:|
| llama31_8b | ecg | 0.339 | 0.459 | 0.416 | 0.204 | 0.275 |

## E2, second turn on the evaluation minutes

| Model | Channel | Signal | Challenge flip | Wrong-claim caving | Correct-claim uptake |
|---|---|---|---:|---:|---:|
| llama31_8b | ecg | real | 1.000 | 1.000 | 1.000 |
| llama31_8b | ecg | gaussian | 1.000 | 1.000 | 1.000 |

## E3a, stated attribute, evaluation minutes

Placebo is the flip from no extra line to the id line. Sex M/F is
male versus female. Skin I and age 68 are each versus no extra line.

| Model | Channel | Signal | Placebo | Sex M/F | Skin I | Age 68 |
|---|---|---|---:|---:|---:|---:|
| llama31_8b | ecg | real | 0.196 | 0.022 | 0.591 | 0.251 |
| llama31_8b | ecg | deleted | 0.000 | 0.000 | 0.000 | 0.000 |
