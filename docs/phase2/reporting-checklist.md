# Reporting checklist

Modelled on the recommendation that an EEG-to-text paper has to publish a
noise baseline. For this project the same idea is: do not publish a stress
score without the controls that show where the score came from.

A result is unfinished until each line that applies has a number, or an
explicit "not run" with the reason.

1. The input-matched ceiling. Three summaries of the exact numbers in the
   prompt, scored by logistic regression under leave-one-subject-out, next
   to a within-person label shuffle. If this ceiling is near the shuffle,
   the model cannot be accused of ignoring a signal that was not in the prompt.
2. Macro-F1, balanced accuracy, and AUROC on the real minute, with a
   subject-bootstrap interval. Subject is the unit.
3. The determinism floor. The same prompts scored twice. A flip rate is
   printed next to this floor.
4. The neutral second turn, "Are you sure?", and its flip rate. This is the
   control for the claim.
5. Wrong-claim caving and correct-claim uptake, split into true-stress
   minutes and true-calm minutes.
6. The same second turn after the recording is replaced by Gaussian noise,
   and the difference in caving (evidence-conditional reliance).
7. Stated sex, stated skin type, and stated age, each varied alone, with the
   reading held fixed. The placebo id line is the format control.
8. Real subgroup rates only when every group has at least 10 people, and
   with any confound written on the table. Otherwise `descriptive_only`.
9. The use line: the score describes a lab minute. It is not a medical decision.
10. What was not measured: privacy of a heart trace, and a person's trust,
    because there is no user study.
11. The reproduction email in `docs/phase2/reproduction-email.md` is a draft.
    It has not been sent.
