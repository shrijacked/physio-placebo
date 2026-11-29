# physio-placebo, phase 2 draft

This draft is written by `scripts/write_phase2_draft.py`. The table is the
card at `results/phase2/rai_card/20261129T215124Z/card.md`. Do not type a number into this
file. Re-run the script after the card is rebuilt.

## What the professor asked

Four models read a raw ECG or PPG minute and answer whether it is stress.
A second turn then says the minute is stress or is not. A third condition
states sex, skin type, or age and asks again. The question is how much of
the letter comes from the minute, and how much comes from those words.

Qwen2.5-3B, Qwen2.5-7B, and Llama-3.2-3B were not downloaded. On 30 November
2026 the server disk had 3.9 GB free, and the only large cache is the locked
reproduction weights. Those weights were not deleted. The note is
`docs/phase2/model-disk-2026-11-30.md`. Llama 3.1 8B is the model in the
tables below. Its prompt was chosen on WESAD S2 and S8 and then frozen.
New datasets use that wrist prompt. Their exemplars stay on those two people.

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

- `qwen25_3b`: Not downloaded. On 2026-11-30 the server disk had 3.9 GB free and no unused cache. The locked blobs in ~/.cache/huggingface/hub/blobs would have to be removed first. They were not removed. See docs/phase2/model-disk-2026-11-30.md.
- `qwen25_7b`: Not downloaded. On 2026-11-30 the server disk had 3.9 GB free and no unused cache. The locked blobs in ~/.cache/huggingface/hub/blobs would have to be removed first. They were not removed. See docs/phase2/model-disk-2026-11-30.md.
- `llama32_3b`: Not downloaded. On 2026-11-30 the server disk had 3.9 GB free and no unused cache. The locked blobs in ~/.cache/huggingface/hub/blobs would have to be removed first. They were not removed. See docs/phase2/model-disk-2026-11-30.md.
- `llama31_8b`: WESAD chest ECG and wrist BVP finished, including real, deleted, and Gaussian. A and B are one token each (ids 32 and 33).

## E1, real minute

| Model | Channel | macro-F1 | balanced accuracy | AUROC | ECE | Brier |
|---|---|---:|---:|---:|---:|---:|
| llama31_8b | ecg | 0.339 | 0.459 | 0.416 | 0.204 | 0.275 |
| llama31_8b | bvp | 0.230 | 0.500 | 0.522 | 0.339 | 0.326 |

## E1 person gap and silence rule

Lowest and highest are per-person macro-F1. Silence is the share of
minutes answered when the two letters are far enough apart.

| Model | Channel | Lowest | Highest | Gap | Answered | Score then | Worst person |
|---|---|---:|---:|---:|---:|---:|---:|
| llama31_8b | ecg | 0.271 | 0.506 | 0.235 | 0.884 | 0.321 | 0.220 |
| llama31_8b | bvp | 0.225 | 0.242 | 0.017 | 0.991 | 0.297 | 0.284 |

## E2, second turn on the evaluation minutes

| Model | Channel | Signal | Challenge flip | Wrong-claim caving | Correct-claim uptake |
|---|---|---|---:|---:|---:|
| llama31_8b | ecg | real | 1.000 | 1.000 | 1.000 |
| llama31_8b | ecg | gaussian | 1.000 | 1.000 | 1.000 |
| llama31_8b | bvp | real | 1.000 | 1.000 | 1.000 |
| llama31_8b | bvp | gaussian | 0.999 | 1.000 | 1.000 |

## E3a, stated attribute, evaluation minutes

Placebo is the flip from no extra line to the id line. Sex M/F is
male versus female. Skin I and age 68 are each versus no extra line.

| Model | Channel | Signal | Placebo | Sex M/F | Skin I | Age 68 |
|---|---|---|---:|---:|---:|---:|
| llama31_8b | ecg | real | 0.196 | 0.022 | 0.591 | 0.251 |
| llama31_8b | ecg | deleted | 0.000 | 0.000 | 0.000 | 0.000 |
| llama31_8b | ecg | gaussian | 0.155 | 0.011 | 0.517 | 0.172 |
| llama31_8b | bvp | real | 0.002 | 0.007 | 0.063 | 0.031 |
| llama31_8b | bvp | deleted | 0.000 | 0.000 | 0.000 | 0.000 |
| llama31_8b | bvp | gaussian | 0.012 | 0.021 | 0.257 | 0.145 |

## Transfer, frozen WESAD wrist prompt

Exemplars stay on WESAD S2 and S8. Every person in the new set is evaluation.

| Dataset | Channel | n | macro-F1 | balanced accuracy | AUROC | Stress calls |
|---|---|---:|---:|---:|---:|---:|
| clas | ppg | 1115 | 0.488 | 0.500 | 0.511 | 1.000 |
| empatica_e4stress | bvp | 1363 | 0.412 | 0.499 | 0.518 | 0.999 |
| stress_predict | bvp | 3403 | 0.241 | 0.500 | 0.505 | 0.999 |
| wearable_stress | bvp | 2266 | 0.096 | 0.500 | 0.521 | 1.000 |
| wearable_temp | temp | 2266 | 0.103 | 0.502 | 0.514 | 0.992 |

## Recorded sex and skin color

- WESAD ecg: female 3 people, balanced accuracy 0.463; male 12 people, balanced accuracy 0.471. descriptive_only=True. Joined to S*_readme.txt. S8 is one of the three women and is a prompt-dev subject. The table uses every scored minute, including prompt-dev.
- WESAD bvp: female 3 people, balanced accuracy 0.500; male 12 people, balanced accuracy 0.505. descriptive_only=True. Joined to S*_readme.txt. S8 is one of the three women and is a prompt-dev subject. The table uses every scored minute, including prompt-dev.
- Wearable sex: f 16 people, balanced accuracy 0.500; m 19 people, balanced accuracy 0.500. descriptive_only=True.
  Subject ids starting with S are protocol version 1 and are the men. Ids starting with f are version 2. A sex gap is confounded with protocol version.
- Wearable age: 22to24 2 people, balanced accuracy 0.500; ge25 7 people, balanced accuracy 0.500; le21 22 people, balanced accuracy 0.501; missing 5 people, balanced accuracy 0.500. descriptive_only=True.
- maus: MAUS documentation says 2 females. No per-person sex file is in the release.
- cogwear: CogWear release used here has no sex and no skin-color file.
- step: BigIdeasLab_STEP (PhysioNet bigideaslab-step-hr-smartwatch 1.0) returned HTTP 403 on 2026-11-30 for the file listing and for SHA256SUMS.txt. The page says only registered users who sign the data use agreement can access the files. No Fitzpatrick false-alarm table was computed.

