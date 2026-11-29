# Wearable stress, infrared thermopile

- Source: the same PhysioNet wearable-device-dataset 1.0.1 stress sessions as the BVP windows. ODC-By. `TEMP.csv` is the Empatica E4 infrared thermopile, degrees Celsius.
- Labels: the same notebook-shaded tag spans as `wearable_stress`. The spans are shifted onto the temperature file's clock.
- Windows: 60 s, stride 30 s. 36 people, 2,266 windows, 238 stress. `f14_a` is skipped because it has no tags.
- This is skin temperature, not a thermal camera. The search log is `docs/phase2/thermal-search-2026-11-30.md`.
