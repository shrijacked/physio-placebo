# Why the datasets are small, and what would be enough

Every count below is written by `scripts/phase2_demographics.py` and
`scripts/phase2_power.py` from `docs/phase2/generated/`. Do not edit the
numbers by hand. Re-run the two scripts.

## Who is in the three locked datasets

- WESAD readmes: 15 people. Gender counts {"male": 12, "female": 3}. Age from 24 to 35, mean 27.5. Skin colour is not in the readmes.
- WESAD windows: 15 subjects, 1042 minutes (731 non-stress, 311 stress).
- MAUS windows: 22 subjects, 1086 minutes. Per-person sex is not in the release. The documentation PDF says two females: True. Age line: The average age among the participants was 23 years with a 1..
- CogWear windows: 10 subjects, 114 minutes. Sex, age, and skin colour are not in the release used here.

The evidence unit is the person. Leave-one-subject-out and the subject
bootstrap both treat one person as one draw. Extra minutes from the same
person do not add people. Two subjects on each dataset are held out to
choose the prompt, so the evaluation counts are 13, 20, and 8.

Lab stress protocols are expensive. The three datasets named in the OSF
registration have 15, 22, and 10 people. Adding people
is an extension. It does not replace those three.

## How many people a difference of 0.05 or 0.10 would need

Formulas, with z from `scipy.stats.norm.ppf` (0.975 and 0.80):

- paired: n = ((z_0.975 + z_0.80) * sd / delta)^2
- two-group, per group: n = 2 * ((z_0.975 + z_0.80) * sd / delta)^2

sd is the sample standard deviation of per-subject macro-F1 on the saved
Qwen3-8B Paradigm A `bin_mean` cell. A paired difference was not saved,
so the same sd is used in both formulas.

| Dataset | Subjects | sd | delta | paired n | n per group |
|---|---:|---:|---:|---:|---:|
| wesad | 13 | 0.096 | 0.05 | 29 | 58 |
| wesad | 13 | 0.096 | 0.10 | 7 | 14 |
| maus | 20 | 0.084 | 0.05 | 22 | 44 |
| maus | 20 | 0.084 | 0.10 | 5 | 11 |
| cogwear | 8 | 0.025 | 0.05 | 2 | 4 |
| cogwear | 8 | 0.025 | 0.10 | 1 | 1 |

A small sd means the per-person scores barely differ, which is what
happens when a model gives nearly the same score to everyone. The
formula then asks for very few people. That is not evidence the
dataset is large enough to detect a real change in the recording.
The two-group column is the count required inside each group.
WESAD's readmes have 3 women, which is below the per-group numbers
for a 0.05 difference on the WESAD spread. A sex rate on WESAD stays
descriptive.

## Datasets this phase will try to add

Checked on 2026-11-28. A download that fails is skipped and the reason
is written in that dataset's note. Nothing here is a promise that the
file arrived.

- PhysioNet wearable-device-dataset 1.0.1. 36 stress sessions, Empatica
  E4 BVP at 64 Hz, subject-info.csv with age and sex, licence ODC-By 1.0.
  Protocol version 1 is the men and version 2 is almost all women, so
  sex is confounded with the protocol. Some later subjects have no age.
  https://physionet.org/content/wearable-device-dataset/1.0.1/
- Stress-Predict. 35 people, 25 women and 10 men, mean age about 32.
  Empatica E4. https://github.com/italha-d/Stress-Predict-Dataset
- EmpaticaE4Stress. 29 people, 21 men and 8 women, ages 20 to 60.
  https://data.mendeley.com/datasets/kb42z77m2g/2
- CLAS. 62 people, ECG and PPG. IEEE DataPort, free login, academic
  licence. https://ieee-dataport.org/open-access/database-cognitive-load-affect-and-stress-recognition
- BigIdeasLab_STEP. 53 people with Fitzpatrick labels and no stress
  task. Optional. It can only speak to false stress alarms at rest.
  The download returned HTTP 403. W3-PPG is the recorded-skin set that
  was scored. Its counts are in `docs/phase2/generated/fairness_tables.json`.
  https://www.physionet.org/content/bigideaslab-step-hr-smartwatch/1.0/

