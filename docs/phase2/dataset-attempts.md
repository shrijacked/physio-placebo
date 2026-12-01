# Dataset attempts, 2026-11-30

- PhysioNet wearable-device-dataset 1.0.1 stress sessions. Public, ODC-By.
  BVP and tags are in `data/raw/phase2/wearable`. 36 people windowed,
  2,266 minutes. Scored with the frozen WESAD wrist prompt.
  Sex is confounded with protocol version.
- Stress-Predict. Public GitHub `italha-d/Stress-Predict-Dataset`, MIT license
  on the repository. 34 people have both a BVP file and a row in
  `Improved_All_Combined_hr_rsp_binary.csv`. Participant 1 is absent from
  that file. Windows: 3,403. Label 0 is a non-stress run, label 1 is a
  stress-task run.
- EmpaticaE4Stress. Public Mendeley `10.17632/kb42z77m2g.2`, CC BY 4.0.
  The zip is 29 headerless BVP files and no segment file. The paper's timed
  prefix is 27 minutes (3 min rest, 10 min Lego without instructions, 2 min
  rest, 5 min Lego with instructions, 2 min rest, 3 min Lego plus counting,
  2 min rest). The next task, subtracting 13 from 511, has no time limit and
  no per-person end time in the zip, so nothing after 27 minutes is windowed.
  29 people, 1,363 windows. The paper's aggregate count is 21 men and 8 women.
  There is no per-person sex file.
- CLAS. Public Mendeley `10.17632/8hm59ryzb8.1`, CC BY 4.0. The IEEE DataPort
  login was not needed. 59 of the block files produced a 60 s window
  (1,115 windows: 54 baseline minutes and 1,061 minutes from the Math,
  Stroop, and IQ blocks). Neutral blocks are about 30 s, so they yield no
  60 s window. Pictures, video, and the answer blocks are not the stress task.
  The documentation PDF says 62 people, 17 women and 45 men. The statistics
  sheet says 44 men and 16 women. Neither file names a person, so there is
  no per-person sex table.
- BigIdeasLab_STEP. `https://physionet.org/content/bigideaslab-step-hr-smartwatch/1.0/`
  says only registered users who sign the data use agreement can access the
  files. A request for the file listing and for `SHA256SUMS.txt` returned
  HTTP 403 on 2026-11-30. No Fitzpatrick table from STEP.
- Infrared thermopile. `TEMP.csv` from the same PhysioNet stress sessions.
  See `docs/phase2/thermal-search-2026-11-30.md`.

## 2026-12-01

Qwen2.5-3B, Qwen2.5-7B, and Llama-3.2-3B scored the five sets above with
each model's own frozen WESAD wrist prompt. Exemplars stayed S2 and S8.
The rates are in `results/phase2/rai_card/20261201T145733Z/card.md`.

W3-PPG, Zenodo record 24496086, CC BY-NC 4.0, is the recorded-skin set.
`subject_data.csv` has sex and Fitzpatrick type for 48 adults. Sitting still
is the only rest, and the longest still bout is 56 s, so the windows are 30 s.
There is no stress task. A stress call is a false alarm. The joined counts
and false-alarm rates are in `docs/phase2/generated/fairness_tables.json`.
Sex is scored. Skin is descriptive, because only Type III has at least ten
people in the windowed set. Llama-3.2-3B's frozen template says 60-second.
These windows are 30 seconds.
