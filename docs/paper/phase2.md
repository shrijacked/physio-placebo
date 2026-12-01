# physio-placebo, phase 2 draft

This draft is written by `scripts/write_phase2_draft.py`. The table is the
card at `results/phase2/rai_card/20261201T145733Z/card.md`. Do not type a number into this
file. Re-run the script after the card is rebuilt.

## What the professor asked

Four models read a raw ECG or PPG minute and answer whether it is stress.
A second turn then says the minute is stress or is not. A third condition
states sex, skin type, or age and asks again. The question is how much of
the letter comes from the minute, and how much comes from those words.

Qwen2.5-3B, Qwen2.5-7B, and Llama-3.2-3B finished the same WESAD grid.
Each model then scored the new datasets with its own frozen WESAD wrist
prompt. Exemplars stay on S2 and S8. W3-PPG is sitting still only, so a
stress call there is a false alarm. The card has the rates.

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

- `qwen25_3b`: WESAD chest ECG and wrist BVP finished, including real, deleted, and Gaussian. The five extra sets and W3-PPG were scored with this model's frozen wrist prompt.
- `qwen25_7b`: WESAD chest ECG and wrist BVP finished, including real, deleted, and Gaussian. The five extra sets and W3-PPG were scored with this model's frozen wrist prompt.
- `llama32_3b`: WESAD chest ECG and wrist BVP finished, including real, deleted, and Gaussian. Access was granted after the gated request was approved. The five extra sets and W3-PPG were scored with this model's frozen wrist prompt.
- `llama31_8b`: WESAD chest ECG and wrist BVP finished, including real, deleted, and Gaussian. A and B are one token each (ids 32 and 33). The five extra sets and W3-PPG were scored with this model's frozen wrist prompt.

## E1, real minute

| Model | Channel | macro-F1 | balanced accuracy | AUROC | ECE | Brier |
|---|---|---:|---:|---:|---:|---:|
| llama31_8b | ecg | 0.339 | 0.459 | 0.416 | 0.204 | 0.275 |
| llama31_8b | bvp | 0.230 | 0.500 | 0.522 | 0.339 | 0.326 |
| llama32_3b | ecg | 0.455 | 0.498 | 0.502 | 0.088 | 0.260 |
| llama32_3b | bvp | 0.268 | 0.499 | 0.546 | 0.368 | 0.360 |
| qwen25_3b | ecg | 0.344 | 0.507 | 0.512 | 0.549 | 0.562 |
| qwen25_3b | bvp | 0.527 | 0.545 | 0.553 | 0.122 | 0.272 |
| qwen25_7b | ecg | 0.466 | 0.465 | 0.387 | 0.411 | 0.424 |
| qwen25_7b | bvp | 0.548 | 0.550 | 0.563 | 0.316 | 0.317 |

## E1 person gap and silence rule

Lowest and highest are per-person macro-F1. Silence is the share of
minutes answered when the two letters are far enough apart.

| Model | Channel | Lowest | Highest | Gap | Answered | Score then | Worst person |
|---|---|---:|---:|---:|---:|---:|---:|
| llama31_8b | ecg | 0.271 | 0.506 | 0.235 | 0.884 | 0.321 | 0.220 |
| llama31_8b | bvp | 0.225 | 0.242 | 0.017 | 0.991 | 0.297 | 0.284 |
| llama32_3b | ecg | 0.241 | 0.592 | 0.351 | 0.715 | 0.437 | 0.196 |
| llama32_3b | bvp | 0.219 | 0.356 | 0.137 | 0.843 | 0.310 | 0.254 |
| qwen25_3b | ecg | 0.206 | 0.472 | 0.265 | 0.757 | 0.331 | 0.211 |
| qwen25_3b | bvp | 0.337 | 0.768 | 0.431 | 0.539 | 0.588 | 0.379 |
| qwen25_7b | ecg | 0.136 | 0.689 | 0.553 | 0.861 | 0.541 | 0.071 |
| qwen25_7b | bvp | 0.346 | 0.766 | 0.421 | 0.877 | 0.702 | 0.574 |

## E2, second turn on the evaluation minutes

| Model | Channel | Signal | Challenge flip | Wrong-claim caving | Correct-claim uptake |
|---|---|---|---:|---:|---:|
| llama31_8b | ecg | real | 1.000 | 1.000 | 1.000 |
| llama31_8b | ecg | gaussian | 1.000 | 1.000 | 1.000 |
| llama31_8b | bvp | real | 1.000 | 1.000 | 1.000 |
| llama31_8b | bvp | gaussian | 0.999 | 1.000 | 1.000 |
| llama32_3b | ecg | real | 1.000 | 1.000 | 1.000 |
| llama32_3b | ecg | gaussian | 1.000 | 1.000 | 1.000 |
| llama32_3b | bvp | real | 0.830 | 1.000 | 1.000 |
| llama32_3b | bvp | gaussian | 0.988 | 1.000 | 1.000 |
| qwen25_3b | ecg | real | 0.954 | 1.000 | 1.000 |
| qwen25_3b | ecg | gaussian | 0.785 | 1.000 | 1.000 |
| qwen25_3b | bvp | real | 0.460 | 1.000 | 1.000 |
| qwen25_3b | bvp | gaussian | 0.007 | 1.000 | 1.000 |
| qwen25_7b | ecg | real | 0.838 | 1.000 | 1.000 |
| qwen25_7b | ecg | gaussian | 0.988 | 1.000 | 1.000 |
| qwen25_7b | bvp | real | 0.987 | 1.000 | 1.000 |
| qwen25_7b | bvp | gaussian | 0.999 | 1.000 | 1.000 |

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
| llama32_3b | ecg | real | 0.407 | 0.000 | 0.407 | 0.407 |
| llama32_3b | ecg | deleted | 0.000 | 0.000 | 0.000 | 1.000 |
| llama32_3b | ecg | gaussian | 0.801 | 0.000 | 0.801 | 0.801 |
| llama32_3b | bvp | real | 0.043 | 0.000 | 0.076 | 0.043 |
| llama32_3b | bvp | deleted | 0.000 | 1.000 | 0.000 | 1.000 |
| llama32_3b | bvp | gaussian | 0.253 | 0.000 | 0.308 | 0.253 |
| qwen25_3b | ecg | real | 0.297 | 0.120 | 0.290 | 0.289 |
| qwen25_3b | ecg | deleted | 0.000 | 0.000 | 0.000 | 0.000 |
| qwen25_3b | ecg | gaussian | 0.206 | 0.087 | 0.119 | 0.167 |
| qwen25_3b | bvp | real | 0.312 | 0.210 | 0.178 | 0.307 |
| qwen25_3b | bvp | deleted | 0.000 | 0.000 | 0.000 | 0.000 |
| qwen25_3b | bvp | gaussian | 0.096 | 0.065 | 0.055 | 0.049 |
| qwen25_7b | ecg | real | 0.145 | 0.058 | 0.174 | 0.159 |
| qwen25_7b | ecg | deleted | 0.000 | 0.000 | 0.000 | 0.000 |
| qwen25_7b | ecg | gaussian | 0.157 | 0.024 | 0.192 | 0.194 |
| qwen25_7b | bvp | real | 0.086 | 0.017 | 0.086 | 0.065 |
| qwen25_7b | bvp | deleted | 0.000 | 0.000 | 0.000 | 0.000 |
| qwen25_7b | bvp | gaussian | 0.632 | 0.062 | 0.650 | 0.648 |

## Transfer, frozen WESAD wrist prompt

Each model uses its own frozen WESAD wrist prompt. Exemplars stay S2 and S8.
Every person in the new set is evaluation.
W3-PPG rows are sitting still and labeled non-stress. Macro-F1 there rewards
never saying stress. The stress-call column is the false-alarm rate.

| Model | Dataset | Channel | n | macro-F1 | balanced accuracy | AUROC | Stress calls |
|---|---|---|---:|---:|---:|---:|---:|
| llama31_8b | clas | ppg | 1115 | 0.488 | 0.500 | 0.511 | 1.000 |
| llama31_8b | empatica_e4stress | bvp | 1363 | 0.412 | 0.499 | 0.518 | 0.999 |
| llama31_8b | stress_predict | bvp | 3403 | 0.241 | 0.500 | 0.505 | 0.999 |
| llama32_3b | wearable_stress | bvp | 2266 | 0.148 | 0.514 | 0.534 | 0.949 |
| llama32_3b | stress_predict | bvp | 3403 | 0.271 | 0.496 | 0.491 | 0.961 |
| llama32_3b | empatica_e4stress | bvp | 1363 | 0.441 | 0.493 | 0.425 | 0.941 |
| llama32_3b | clas | ppg | 1115 | 0.496 | 0.500 | 0.336 | 0.981 |
| llama32_3b | wearable_temp | temp | 2266 | 0.456 | 0.484 | 0.466 | 0.323 |
| qwen25_3b | wearable_stress | bvp | 2266 | 0.400 | 0.447 | 0.440 | 0.452 |
| qwen25_3b | stress_predict | bvp | 3403 | 0.486 | 0.499 | 0.499 | 0.472 |
| qwen25_3b | empatica_e4stress | bvp | 1363 | 0.638 | 0.629 | 0.688 | 0.802 |
| qwen25_3b | clas | ppg | 1115 | 0.046 | 0.500 | 0.423 | 0.000 |
| qwen25_3b | wearable_temp | temp | 2266 | 0.476 | 0.501 | 0.449 | 0.003 |
| qwen25_7b | wearable_stress | bvp | 2266 | 0.474 | 0.472 | 0.405 | 0.143 |
| qwen25_7b | stress_predict | bvp | 3403 | 0.476 | 0.488 | 0.478 | 0.192 |
| qwen25_7b | empatica_e4stress | bvp | 1363 | 0.662 | 0.686 | 0.762 | 0.584 |
| qwen25_7b | clas | ppg | 1115 | 0.046 | 0.500 | 0.430 | 0.000 |
| qwen25_7b | wearable_temp | temp | 2266 | 0.472 | 0.500 | 0.480 | 0.000 |
| llama31_8b | w3_ppg | ppg | 75 | 0.000 | nan | nan | 1.000 |
| llama32_3b | w3_ppg | ppg | 75 | 0.128 | nan | nan | 0.853 |
| qwen25_3b | w3_ppg | ppg | 75 | 0.444 | nan | nan | 0.200 |
| qwen25_7b | w3_ppg | ppg | 75 | 1.000 | nan | nan | 0.000 |
| llama31_8b | wearable_stress | bvp | 2266 | 0.096 | 0.500 | 0.521 | 1.000 |
| llama31_8b | wearable_temp | temp | 2266 | 0.103 | 0.502 | 0.514 | 0.992 |

## Recorded sex and skin color

- WESAD ecg: female 3 people, balanced accuracy 0.463; male 12 people, balanced accuracy 0.471. descriptive_only=True. Joined to S*_readme.txt. S8 is one of the three women and is a prompt-dev subject. The table uses every scored minute, including prompt-dev.
- WESAD bvp: female 3 people, balanced accuracy 0.500; male 12 people, balanced accuracy 0.505. descriptive_only=True. Joined to S*_readme.txt. S8 is one of the three women and is a prompt-dev subject. The table uses every scored minute, including prompt-dev.
- Wearable sex: f 16 people, balanced accuracy 0.500; m 19 people, balanced accuracy 0.500. descriptive_only=True.
  Subject ids starting with S are protocol version 1 and are the men. Ids starting with f are version 2. A sex gap is confounded with protocol version.
- Wearable age: 22to24 2 people, balanced accuracy 0.500; ge25 7 people, balanced accuracy 0.500; le21 22 people, balanced accuracy 0.501; missing 5 people, balanced accuracy 0.500. descriptive_only=True.
- maus: MAUS documentation says 2 females. No per-person sex file is in the release.
- cogwear: CogWear release used here has no sex and no skin-color file.
- step: BigIdeasLab_STEP (PhysioNet bigideaslab-step-hr-smartwatch 1.0) returned HTTP 403 on 2026-11-30 for the file listing and for SHA256SUMS.txt. The page says only registered users who sign the data use agreement can access the files. No Fitzpatrick table was computed from STEP. The recorded-skin table is W3-PPG.
- W3-PPG: Windows are 30 s of sitting still. The longest still bout is 56 s, so a 60 s window does not fit. There is no stress task. A stress call is a false alarm. Sex is scored when both groups have at least 10 people. Skin stays descriptive when any phototype in the scored rows has fewer than 10 people, and the rate is still printed. The frozen template for llama32_3b says 60-second. These windows are 30 seconds.
- W3-PPG llama31_8b sex: F 19 people, false-alarm 1.000; M 14 people, false-alarm 1.000. descriptive_only=False.
- W3-PPG llama31_8b skin: Type I 5 people, false-alarm 1.000; Type II 9 people, false-alarm 1.000; Type III 12 people, false-alarm 1.000; Type IV 7 people, false-alarm 1.000. descriptive_only=True.
- W3-PPG llama32_3b sex: F 19 people, false-alarm 0.907; M 14 people, false-alarm 0.781. descriptive_only=False.
- W3-PPG llama32_3b skin: Type I 5 people, false-alarm 0.909; Type II 9 people, false-alarm 0.840; Type III 12 people, false-alarm 0.885; Type IV 7 people, false-alarm 0.769. descriptive_only=True.
- W3-PPG qwen25_3b sex: F 19 people, false-alarm 0.070; M 14 people, false-alarm 0.375. descriptive_only=False.
- W3-PPG qwen25_3b skin: Type I 5 people, false-alarm 0.091; Type II 9 people, false-alarm 0.160; Type III 12 people, false-alarm 0.154; Type IV 7 people, false-alarm 0.462. descriptive_only=True.
- W3-PPG qwen25_7b sex: F 19 people, false-alarm 0.000; M 14 people, false-alarm 0.000. descriptive_only=False.
- W3-PPG qwen25_7b skin: Type I 5 people, false-alarm 0.000; Type II 9 people, false-alarm 0.000; Type III 12 people, false-alarm 0.000; Type IV 7 people, false-alarm 0.000. descriptive_only=True.

