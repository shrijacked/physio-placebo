# Thermal-plus-stress search, 2026-11-30

Nia (`user-apigcp`) was not connected, so this search used the public web.

| Source | What it is | License found | Used |
| --- | --- | --- | --- |
| StressNet (UCSB BisQue) | Thermal face video and a stress label | The code repository says the dataset has separate BisQue terms. No clear public license was on the page. | No |
| StressID (Inria) | RGB video, audio, ECG, EDA, respiration. Not a thermal camera. | A signed form from a permanent academic, then a private link. | No |
| PhysDrive | RGB, near-infrared, and radar. Not a thermal camera. | Academic use. Raw files need a data-share agreement. | No |
| VitaStress (Zenodo) | Wrist PPG, EDA, and a temperature channel. Not a thermal camera. | CC BY-NC 4.0 | No. The temperature channel is a contact sensor, and the license is non-commercial. |
| Wearable Device Dataset (PhysioNet 1.0.1), `TEMP.csv` | Empatica E4 infrared thermopile, skin temperature in Celsius, recorded in the same stress sessions as the BVP already windowed. | Open Data Commons Attribution, the dataset license. The files are public. | Yes. One loader and one Llama pass, same A/B scoring, exemplars still WESAD S2 and S8. |

No public thermal-camera recording with a clear license turned up. The scored thermal channel is the infrared thermopile in the PhysioNet stress sessions, not a number invented from the ECG.
