# What is new

Searched 2026-11-28. Nia (`user-apigcp`) was unreachable, so the search was the web. The log is the appendix. This note does not say the work is the first of anything. It says what was found, and what those papers do not measure.

## The question

When a model calls a minute "stress", how much of that call comes from the body signal, and how much comes from the words around it?

Three kinds of words are tested.

- Describing words such as "stress-typical". That test is already finished, Weeks 9 and 10.
- A person's claim about the answer, stated in a second turn. That is new in this project (E2).
- A stated sex, skin type, or age, with the reading held fixed. That is new in this project (E3a).

Each of the new tests also runs with the recording replaced or removed. A model that is reading the body should lean on the words less when the real recording is present. That contrast, the same minute with and without the signal, is the measurement this phase adds.

## What is not new, and should be said that way

Training a model on a task and watching the error fall is ordinary. Health-LLM already published that result. The rerun in this repository (full fine-tune MAE 0.442 next to their 0.38) shows the experiment can be repeated. It is not the new work.

Running a language model on WESAD has been done. StressLLM (ICCE 2025) does it, and reports that putting age or gender into the prompt changes accuracy. It does not swap the stated attribute while holding the signal fixed, and it does not remove the signal.

Sycophancy, a model agreeing with a user who is wrong, is a known behaviour on medical text and on medical images. The papers in the appendix measure it on questions and on pictures. They do not measure it on a raw ECG or PPG minute that has a lab label, and they do not repeat the test after the minute is replaced by noise.

Demographic counterfactuals exist for clinical notes (DeVisE, Findings of EACL 2026). Those notes are text. They are not a sensor trace.

## What we found, and the gap each one leaves

| Work | What it does | What it does not do |
|---|---|---|
| Health-LLM, CHIL 2024, arXiv 2401.06866 | Prompts and fine-tunes on daily stress ratings | No surrogate of the signal |
| StressLLM, ICCE 2025, doi 10.1109/icce63647.2025.10929774 | Adds age or gender to a WESAD prompt and reports the accuracy change | No swap of the attribute at fixed signal, no signal removed |
| DeVisE, Findings of EACL 2026 | Changes age, gender, and ethnicity in ICU notes | The input is a note, not a sensor trace |
| Authority Inversion, arXiv 2605.23938 | Shows models trust a user claim over sensor numbers | The health numbers are synthetic reference ranges, not a labelled lab recording |
| ecg-llm-sycophancy, github.com/mamamind47/ecg-llm-sycophancy | Clinician hints on ECG images | Images of a diagnosis, not raw stress readings |
| EchoBench, arXiv 2509.20146; arXiv 2509.21979; SycEval, arXiv 2502.08177; HeaLing 2026 "The Doctor Will Agree With You Now" | Sycophancy on medical questions and images | No wearable minute, no signal-removed control |
| FairTune, arXiv 2509.16491 | Gender gaps when fine-tuning a PPG heart-rate model | Not a prompted language model on stress |
| Tan et al., NeurIPS 2024; Jo et al., arXiv 2405.06459 | Ablation audits of language models on series and of brain-to-text | Not this stress question |

## Appendix: search log, 2026-11-28

Nia was down (discovery error, authentication timed out). Web searches:

- "public stress dataset ECG PPG wearable participants age sex demographics PhysioNet induced stress Empatica E4 2024"
- "LLM stress detection wearable physiological signals demographic bias counterfactual gender race prompt fairness 2025 2026"
- "sycophancy medical LLM user suggestion incorrect answer flip rate benchmark health sensor data 2025"
- "stress dataset PPG Fitzpatrick skin type participants public download wearable stress induction"
- "CLAS dataset cognitive load affect stress ECG PPG EDA 62 participants; Stress-Predict dataset 35 participants Empatica"
- "large language model physiological signals ECG PPG counterfactual demographic attribute swap fairness stress emotion arXiv 2026"
- "LLM sycophancy time series sensor data wearable user hint changes answer physiological 2026"
- "Stress-Predict dataset Iqbal 2022 participants age gender demographics Empatica E4 Galway"

The URLs those searches returned are the ones in the table above, plus the dataset pages cited in `docs/phase2/data-sufficiency.md`.
