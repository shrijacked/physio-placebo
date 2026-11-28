# Dataset attempts, 2026-11-28

- PhysioNet wearable-device-dataset 1.0.1 stress sessions. The files are public.
  BVP and tags are downloaded into `data/raw/phase2/wearable`. The stress
  spans are the intervals shaded in the authors' notebook. Sex is confounded
  with protocol version: subject ids starting with S are version 1, and the
  subject-info file shows those rows are male. Ids starting with f are
  version 2.
- Stress-Predict, EmpaticaE4Stress, CLAS, and the skin-tone probe were not
  downloaded in this pass. CLAS needs an IEEE login. The wearable set is the
  one with a public age and sex file and a quoted segment map, so it is the
  one the loader windows. The others stay skipped until a download succeeds.
