# Draft email to the Health-LLM authors

Not sent. The user sends it.

---

Subject: Reproduction script for the PMData stress comparison

Hello,

I am a student at Plaksha University working with Dr. Siddharth. I repeated
the PMData stress comparison from Health-LLM.

The zero-shot MedAlpaca-7b run, scored by the first number in the reply and
without retuning that scorer, has MAE 2.689 ± 0.038 against the paper's
0.76 ± 0.1. A full fine-tune of the same model has MAE 0.442, next to the
paper's 0.38.

The commands and the locked settings are in the repository:

- `docs/fidelity-anchor.md`
- `scripts/run_medalpaca_anchor.py`
- `scripts/run_healthllm_fullft.py`
- `configs/healthllm_fullft.lock.yaml`

I am sending the reproduction script before any submission, as the project
plan requires. I have not changed the first-number scorer to close the gap.

Thank you,
Shrijak Kumar
