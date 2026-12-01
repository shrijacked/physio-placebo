# Model download attempt, 2026-11-30

The three models named in `configs/models.yaml` were not downloaded.

Server `shrijak@10.1.45.49`, filesystem `/dev/nvme0n1p5`: 392 GB, 368 GB used, 3.9 GB free. Home, `/`, and `/tmp` are that filesystem.

`~/.cache/huggingface/hub` is 71 GB, almost all in `blobs`. A walk of snapshot symlinks found one unreferenced blob, and that file is 0 bytes (`.huggingface-shared-blobs`). `models--meta-llama--Llama-3.1-8B` (the non-Instruct directory) is 0 GB.

Cache attributed to each model directory:

| directory | size |
| --- | --- |
| `models--medalpaca--medalpaca-7b` | 26.95 GB |
| `models--Qwen--Qwen2.5-VL-7B-Instruct` | 16.60 GB |
| `models--Qwen--Qwen3-8B` | 16.40 GB |
| `models--meta-llama--Llama-3.1-8B-Instruct` | 16.07 GB |
| `models--meta-llama--Llama-3.1-8B` | 0.00 GB |

Those four non-empty directories are the locked reproduction weights. The plan says not to delete them in the same step as finding the shortage. No download was started, because a Qwen2.5-3B fp16 snapshot is larger than the 3.9 GB free and a failed write would fill the shared disk. The directory that would have to be removed before the three models can be downloaded is `~/.cache/huggingface/hub/blobs`, which holds those locked weights. It was not removed.

On 2026-12-01 the MedAlpaca weights were removed after the reported numbers were checked. The supervisor report already has the zero-shot MAE 2.689 ± 0.038, the 14-day-average MAE 0.841 ± 0.016, and the full fine-tune sampling MAE 0.442 ± 0.007. The per-item files are `results/anchor/medalpaca/server_run/` and `results/comparison/medalpaca_fullft/run1/`. The 15 blobs belonged only to `models--medalpaca--medalpaca-7b` (26.95 GB). Llama-3.1-8B-Instruct, Qwen3-8B, and Qwen2.5-VL-7B-Instruct were left in place. Free space after the deletion was 30 GB.
