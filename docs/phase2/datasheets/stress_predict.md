# Stress-Predict

- Source: https://github.com/italha-d/Stress-Predict-Dataset. MIT license on the repository. Cite Iqbal et al., Sensors 2022, doi 10.3390/s22218135.
- People windowed: 34. Participant 1 has no row in the binary file.
- Sensor: Empatica E4 BVP. The file header is a unix start and 64 Hz.
- Labels: `Processed_data/Improved_All_Combined_hr_rsp_binary.csv`. 0 is non-stress, 1 is a stress task. A contiguous run is one segment.
- Windows: 60 s, stride 30 s, cut inside one run. 3,403 windows, 1,076 stress.
- Sex: not a per-person file in this copy. The paper reports 25 women and 10 men. No sex table was invented.
- Skin color: not recorded.
