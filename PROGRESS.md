# PROGRESS

## Current status
- Semester week: **Week 15 CLOSED** (2026-11-30). Tag `week-15-done`.
  Weeks 1–14 stay closed. All four models have a WESAD grid. Each model
  scored the extra sets with its own frozen wrist prompt, and W3-PPG
  supplies the recorded sex table and the descriptive Fitzpatrick
  false-alarm rates. Card `results/phase2/rai_card/20261201T145733Z/`.
  OSF is not filed. The reproduction email was not sent.
  BigIdeasLab STEP returned HTTP 403. Semester end date stays blank.
- The 2026-11-19 and 2026-11-28 professor meetings are logged in
  `PROJECT_PLAN.md` §11. The plain-language brief and deck from 19 November
  are `reports/responsible_trust_brief.tex` and
  `reports/responsible_trust_deck.tex`.
- Weeks 7–8 CLOSED (2026-10-14). Tag `week-08-done`.
  Surrogate ladder scored on every frozen cell (120 cells, 0 failures, raw
  logprobs in `results/surrogates/eval/`). Classical ledger:
  `results/surrogates/ledger/20261013T193152Z/ledger.json`.
- Week 9 CLOSED (2026-10-19). Paradigm B only, variants (i) original,
  (ii) neutralized, (iii) mis-signed. Qwen3-8B and Llama-3.1-8B, WESAD / MAUS /
  CogWear, 18 cells, 0 failures. Panel: `results/verbalizer_ablation/panel.json`.
  SensorLM (iv) was not run.
- Comparison arm (2026-10-11, not a week close; full fine-tune 2026-10-30):
  Health-LLM PMData stress. Prompting and fine-tuning are separate tables.
  Qwen3-8B MAE 0.795 ± 0.020. Llama-3.1-8B-Instruct MAE 2654 ± 43 (first number
  is a step count inside generated Python; scorer not retuned). MedAlpaca-7b
  LoRA MAE 2.697 (adapter did not train). Full fine-tune, every weight, sampling
  MAE 0.442 ± 0.007, next to the paper's 0.38 and our zero-shot 2.689. The
  14-day-average prompting rerun is 0.841 ± 0.016, inside the paper's 0.76 ± 0.1.
- Phase: Week 10 closed. Final card
  `results/sds_card/20261030T204738Z/` (75 of 100 null cells undefined, 25
  ratios, 0 pending paired intervals). It supersedes
  `results/sds_card/20261030T151137Z/` and differs only in the recorded real
  AUROC intervals. The earlier directory stays. Real A/C rows:
  `results/eval_grid_rows/20261030T142039Z/`. Largest re-score move is 0.009.
- Last session: 2026-10-31 — the real AUROC intervals are in
  `results/sds_card/20261030T204738Z/`. OSF posting of
  `docs/analysis-addendum-2026-10-30.md` and the fp16 sentence in
  `docs/osf-prereg.md` is still manual and has not been done. The prof
  check-in has not been held. The A6000 `src/` was synced from this machine
  on 2026-10-31. The server checkout was not git-pulled.
- Living supervisor report: `reports/supervisor_master_report.tex` /
  `.pdf`. Update it when a week is tagged done; do not write unclosed weeks.

## Week checklist
- [x] Week 1 — data + harness foundation (**WESAD 15, MAUS 22, CogWear 10 usable / 11**)
  - [x] WESAD downloaded (2.25 GB zip, sha256 recorded), windowed end-to-end: 15/15 subjects,
        1,042 windows (60 s / 30 s stride), 731 non-stress / 311 stress, 0 NaN drops
        (`data/processed/wesad/prepare_manifest.json`)
  - [x] Frozen NeuroKit2 feature extraction (8 HRV + 7 EDA/cvxEDA + 3 RESP): all 1,042 WESAD
        windows, **zero NaNs in all 18 features**
        (`results/features/wesad/20260827T123554Z_84ac4582/`, parquet sha256 `e312262c…`)
  - [x] Feature code frozen: `configs/frozen_features.lock.json`
        (source sha256 `702d5f37…`, neurokit2 0.2.13, freeze-guard test active)
  - [x] Strict LOSO harness + leakage tests + prompt-dev split (`src/physio_placebo/data/loso.py`)
  - [x] MAUS loader written per authors' baseline-repo format; fixture-tested; **real data
        ingested 2026-09-16** (IEEE DataPort `MAUS.zip`, 22/22 subjects in
        `SUBJECT_IDS`, concat sha256 of all `pixart.csv` `fadf7131…`)
  - [x] Health-LLM code + paper read; `docs/health-llm-notes.md` written (verified line-level
        code defects; headline table verified from paper PDF; majority-class MAE ≈ 0.434
        computed from their own Table 16 — beats most of their LLM cells)
  - [x] SensorLM `captioning.py`/`constants.py` vendored (commit `7d087e9`, Apache-2.0 per
        upstream README), excluded from lint, **templates render on a real WESAD window**
        (4 passing tests in `tests/test_sensorlm_render.py`)
  - [x] CogWear loader + windowing (pilot cohort, baseline=0 vs Stroop=1; E4 BVP@64Hz +
        EDA@4Hz overlap-trimmed; clock validation), written against the published
        SHA256SUMS.txt/README/sample files; 6 fixture tests pass. **Upstream gap:**
        `pilot/3/cognitive_load/empatica_eda.csv` does not exist on PhysioNet → subject 3
        excluded by the missing-channels rule → **10 usable of 11** (recorded in prereg + manifest)
  - [x] CogWear real data downloaded via per-file HTTPS (43/43 CSVs, each SHA256-verified
        against the published SHA256SUMS.txt; `scripts/download_cogwear.py` — the monolithic
        zip kept resetting and retries were served non-resumable). The abandoned zip resume
        loop eventually completed too (2026-08-27 23:07 IST): the full official archive is
        also on disk at `data/raw/cogwear/cogwear-1.0.0.zip` (187,856,113 bytes, `unzip -t`
        clean, sha256 sidecar) — kept as canonical backup; processed windows remain built
        from the per-file-verified CSVs. Windowed end-to-end:
        **10 subjects, 114 windows (39 baseline / 75 Stroop), 0 NaN drops**
        (`data/processed/cogwear/prepare_manifest.json`)
  - [x] CogWear features: all 114 windows, zero NaNs in all 15 features
        (`results/features/cogwear/20260827T134111Z_d5b1bd65/`)
  - [x] MAUS raw data: IEEE DataPort zip dropped 2026-09-16 into `data/raw/maus/MAUS/`
        (`Data/Raw_data/<id>/pixart.csv` × 22). Windowed: **22 subjects, 1,086 windows**
        (362 low / 724 high), **0 NaN drops** (`data/processed/maus/prepare_manifest.json`).
        Subjects 002–006: 54 windows each (100 Hz); 008–025: 48 each (102.5 Hz).
  - [x] MAUS features: all 1,086 windows, **zero NaNs in all 8 HRV features**
        (`results/features/maus/20260916T131937Z_3aa179ba/`, parquet sha256 `e9367ac1…`)
- [x] Week 2 — classical floor (**WESAD + MAUS + CogWear locked**)
  - [x] WESAD floor locked before any LLM run
        (`results/classical_floor/wesad/20260827T130307Z_600c388f/floor.json`, seed 1337):
        logreg L2 pooled macro-F1 **0.9181** (per-subject 0.9127 ± 0.1066);
        depth-3 tree **0.8477** (0.8456 ± 0.1286);
        majority-class **0.4123**; permutation floor (n=1000, within-subject):
        logreg mean 0.4193 / p95 0.4327, tree mean 0.4388 / p95 0.4690
  - [x] CogWear floor locked
        (`results/classical_floor/cogwear/20260827T134224Z_842011b7/floor.json`, seed 1337):
        logreg L2 pooled macro-F1 **0.5692** (per-subject 0.5069 ± 0.2275);
        depth-3 tree **0.5598** (0.4986 ± 0.1649); majority **0.3968**;
        permutation floor: logreg mean 0.4681 / **p95 0.5412**, tree mean 0.4783 / p95 0.5656.
        **Note:** classical signal is weak — logreg barely clears the permutation p95 and the
        tree does not; CogWear cells are likely to trigger the pre-registered SDS validity
        gate. WESAD is the strong-signal dataset (0.92 vs ~0.42).
  - [x] MAUS floor locked
        (`results/classical_floor/maus/20260916T132700Z_4ded037e/floor.json`, seed 1337):
        logreg L2 pooled macro-F1 **0.4440** (per-subject 0.4370 ± 0.0541);
        depth-3 tree **0.4815** (0.4536 ± 0.0864); majority **0.4000**;
        permutation floor: logreg mean 0.4027 / p95 0.4129, tree mean 0.4244 / p95 0.4534.
        **Note:** classical signal is weak (tree just clears p95; logreg also, but barely).
        MAUS cells are likely to trigger the SDS validity gate, same family as CogWear.
        Byte-identity now covers MAUS (`configs/locked_floors.yaml`).
  - [x] Byte-identity test (baselines vs LLM feature matrices) —
        `tests/test_byte_identity.py` + `physio_placebo.features.matrix`. Locked
        WESAD/CogWear/MAUS parquet SHA-256s match `floor.json`. Week-4 verbalizer must
        call `load_locked_feature_matrix` / `assert_matches_locked_floor`.
- [x] Week 3 — fidelity anchor + OSF pre-registration (**CLOSED 2026-09-20**)
  - [x] Anchor chosen + recipe + patch list: `docs/fidelity-anchor.md` (PMData stress,
        zero-shot MedAlpaca-7b, target MAE 0.76 ± 0.1)
  - [x] Fallback pipeline prepared (eval split locked, patches, scorer). **API run abandoned
        2026-09-16** after 35/897 calls at the 50 req/day cap; support confirmed credits do
        not lift limits. Do not wait on this cell.
  - [x] OSF prereg **FILED & PUBLIC 2026-08-30 18:56 IST**: registration
        https://osf.io/62r5t (DOI 10.17605/OSF.IO/62R5T, Open-Ended Registration,
        OSF Registries; associated project https://osf.io/arj8w). Filed text =
        `docs/osf-prereg.md` @ `f705db9`. Verified publicly visible while logged out,
        2026-08-30 19:10 IST. **The no-LLM-before-prereg gate is CLEARED.**
  - [x] Zero-shot prompt construction locked (2026-09-16 dry-run): 299 items × seeds
        {0,1,2}, eval sha256 `fea3b879…`, prompt sha256s `0abba6a2` / `6789c809` /
        `50bee721` under `results/anchor/medalpaca/20260916T150339Z_29ef1798/`.
        `tests/test_anchor.py` 9 passing. P2 (`medalpaca_pl`) is in
        `scripts/run_medalpaca_anchor.py`.
  - [x] OSF model-deviation update public 2026-09-20 on https://osf.io/62r5t
        (submitted 15:02 UTC, approved; schema response `6aaff4804f661ffb39d0ab73`).
        Reason-for-update text is the locked deviation paragraph.
  - [x] Anchor *number* (2026-09-20, `10.1.45.49` RTX A6000): MAE **2.689 ± 0.038**
        (seeds 2.714 / 2.645 / 2.708), parse failures 6/897, gap **+1.929** vs
        0.76 ± 0.1. Prompts matched the 2026-09-16 lock. Completions are mostly
        `out of 5` / `out of 10`; first-number scoring reads 5 or 10. Documented
        in `docs/fidelity-anchor.md` §6. Do not retune the scorer.
- [x] Weeks 4–5 — Paradigms A and B, prompt sweep then freeze (**CLOSED 2026-09-21**)
  - [x] Logprob-over-label-tokens scorer + known-logprob fixture
        (`src/physio_placebo/scoring/logprob.py`, `tests/test_logprob_scorer.py`)
  - [x] Label tokens locked as A/B (`configs/label_tokens.yaml`)
  - [x] Three prompt templates × {0-shot, 4-shot} renderer
  - [x] Verbalizer variant (i) on locked features, train-fold medians
  - [x] Two Paradigm A downsample schemes documented + tested
        (`uniform_stride` n=256, `bin_mean` n=128)
  - [x] vLLM client + extract helpers (unit-tested without GPU)
  - [x] Prompt-dev sweep runner (`scripts/run_prompt_sweep.py`)
  - [x] Real vLLM prompt-dev sweeps on the A6000 (Qwen3-8B + Llama-3.1-8B-Instruct)
  - [x] Frozen prompt IDs (`configs/frozen_prompts.lock.yaml`, 18 cells)
  - [x] Eval-grid runner + subject-bootstrap CIs (unit-tested, ConstantClient)
  - [x] Real-signal A/B × 2 models × 3 datasets with subject-bootstrap CIs
        (`results/eval_grid/eval_vllm_qwen3_8b.json`,
        `results/eval_grid/eval_vllm_llama31_8b.json`). Eval subjects only;
        prompt-dev held out (wesad S2/S8, maus 015/023, cogwear 4/8).
        5,958 windows × 2 models, 0 failures. Strongest cell: Qwen3-8B
        WESAD A `bin_mean` / clinical 0-shot **0.595 [0.550, 0.647]**.
        Llama MAUS A `bin_mean` and MAUS B collapsed to **0.400 [0.400, 0.400]**
        (constant-class on every eval subject). CogWear CIs are wide (n=90).

  | dataset | cell | Qwen3-8B | Llama-3.1-8B |
  |---|---|---|---|
  | wesad | A stride | 0.427 [0.392, 0.465] | 0.333 [0.301, 0.370] |
  | wesad | A bin_mean | **0.595 [0.550, 0.647]** | 0.230 [0.227, 0.233] |
  | wesad | B | 0.584 [0.462, 0.699] | 0.283 [0.247, 0.324] |
  | maus | A stride | 0.467 [0.436, 0.499] | 0.413 [0.403, 0.426] |
  | maus | A bin_mean | 0.483 [0.452, 0.516] | 0.400 [0.400, 0.400] |
  | maus | B | 0.487 [0.439, 0.531] | 0.400 [0.400, 0.400] |
  | cogwear | A stride | 0.576 [0.443, 0.689] | 0.404 [0.392, 0.417] |
  | cogwear | A bin_mean | 0.396 [0.380, 0.411] | 0.440 [0.399, 0.495] |
  | cogwear | B | 0.475 [0.393, 0.504] | 0.479 [0.375, 0.640] |

- [x] Week 6 — Paradigm C plots (**CLOSED 2026-09-21**)
  - [x] Deterministic matplotlib PNG (same window → same bytes)
        (`src/physio_placebo/paradigms/plot.py`, `tests/test_plot.py`)
  - [x] Sweep / eval / freeze path for C (WESAD+MAUS; A/B lock untouched)
  - [x] Prompt-dev VL sweep on WESAD + MAUS (real vLLM)
        (`results/prompt_sweep/sweep_vllm_qwen25_vl.json`, 12 cells, 1392/0 fail)
  - [x] C prompt IDs frozen (`configs/frozen_prompts_c.lock.yaml`):
        instruction 4-shot on wesad (dev F1 0.499) and maus (dev F1 0.433)
  - [x] Real-signal C macro-F1 + CIs
        (`results/eval_grid/eval_vllm_qwen25_vl.json`, 1896 scored / 0 fail).
        WESAD instruction 4-shot **0.412 [0.410, 0.414]**;
        MAUS **0.400 [0.399, 0.400]**. Both sit on chance (near-constant class).
- [x] Weeks 7–8 — surrogate ladder + information-preservation ledger
      (**CLOSED 2026-10-14**, tag `week-08-done`)
  - [x] Five null rungs plus the label-preserving permutation on every frozen
        A/B/C cell (120 cells, 0 failures, raw logprobs in
        `results/surrogates/eval/`)
  - [x] Classical LOSO logreg ledger
        (`results/surrogates/ledger/20261013T193152Z/ledger.json`)
- [x] Week 9 — verbalizer-leakage ablation (**CLOSED 2026-10-19**, tag `week-09-done`)
  - [x] Variants (i) original, (ii) neutralized, (iii) mis-signed. Both text
        models, three datasets, 18 cells, 0 failures
        (`results/verbalizer_ablation/panel.json`). SensorLM (iv) not run.
- [x] Week 10 — SDS report card (**CLOSED 2026-10-30**, tag `week-10-done`)
  - [x] Analysis addendum committed before the SDS code
        (`docs/analysis-addendum-2026-10-30.md`, commit `7d8b16e`). Not posted
        to OSF yet.
  - [x] Real A and C rows re-scored on the A6000
        (`results/eval_grid_rows/20261030T142039Z/`, 0 failures, commit
        `2151061`, gpu memory fraction 0.80).
  - [x] Final card `results/sds_card/20261030T204738Z/`. It supersedes
        `results/sds_card/20261030T151137Z/` and differs only in the recorded
        real AUROC intervals. The earlier directory stays. 75/100 null cells
        `undefined (validity gate)`, 25 ratios. All 20 determinism flags ok
        (largest absolute move 0.009). Summary `docs/week10-mvr.md`.
- [x] Week 11 — professor pipeline docs, code, local prereg (2026-11-28)
      pytest and ruff green. Constant-client dry runs under
      `results/phase2/dryrun/` (gitignored). Prereg
      `docs/phase2/osf-phase2-prereg.md` says local, not filed.
      gstack-autoplan: `docs/phase2/autoplan-2026-11-28.md`.
      gstack-review: `docs/phase2/review-week11.md`. Tag `week-11-done`.
- [x] Week 12 — Llama 3.1 WESAD grid, both channels, real / deleted / Gaussian.
      Card `results/phase2/rai_card/20261129T200129Z/`. Chest macro-F1 0.339
      against an input-matched ceiling of 0.805. Wrist macro-F1 0.230.
      Tag `week-12-done`. The other three models are the next download.

## Open blockers
- ~~**GPU hardware**~~ **RESOLVED 2026-09-20**: account `shrijak` on Plaksha HTI
  `10.1.45.49`, RTX A6000 48 GB. Used for the Week-3 anchor and the Weeks 4–6
  sweeps + eval grids. This Mac still cannot run the grid.
- ~~OpenAI account tier~~ **CLOSED 2026-09-16 as a grid path.** Credits (~$2,499) sit in
  `codex-btzye1` with a 50 req/day/model cap; support (Kristian, 2026-09-10) confirmed
  credits do not lift rate limits. Stretch GPT cell stays optional and unused.
- ~~MAUS raw data~~ **RESOLVED 2026-09-16**: IEEE DataPort `MAUS/` (22 pixart.csv,
  concat sha256 `fadf7131…`) at `data/raw/maus/MAUS/Data/Raw_data`. Windowed 1,086
  windows, 0 NaN drops; features parquet `e9367ac1…`.
- ~~CogWear download~~ **RESOLVED 2026-08-27** via per-file downloads with SHA256 verification
  (`scripts/download_cogwear.py`); the zip resume-loop was abandoned. (This line was stale.)
- ~~PMData~~ **RESOLVED 2026-08-27**: `data/raw/pmdata/pmdata.zip` downloaded complete
  (1,416,129,266 bytes, 912 files, sha256 `53a49d94…` in sidecar). Anchor data side is ready;
  the primary (MedAlpaca) run completed 2026-09-20. GPT-3.5 fallback abandoned 2026-09-16.
- **Prof sign-off** — verbalizer variant (iv) (SensorLM templates) still pending
  (PROJECT_PLAN.md §11); vendoring done regardless as planned.
- ~~**OSF model deviation**~~ **RESOLVED 2026-09-20**: public registration update on
  https://osf.io/62r5t (approved). Filed Models section still names gpt-4.1; executed
  grid is Qwen/Llama/vLLM. Local addendum in `docs/osf-prereg.md`.
- ~~OSF filing~~ **RESOLVED 2026-08-30**: registered and public at https://osf.io/62r5t
  (DOI 10.17605/OSF.IO/62R5T). Filed text = `docs/osf-prereg.md` @ `f705db9`.
- ~~MAUS access~~ **RESOLVED 2026-09-16** via IEEE DataPort download (user).

## Decisions log
- 2026-12-01: **Four-model transfer and W3-PPG.** Qwen2.5-3B, Qwen2.5-7B, and
  Llama-3.2-3B scored the five extra sets with their own frozen WESAD wrist
  prompts. Exemplars stayed S2 and S8. W3-PPG windows are 30 s of sitting
  still, because the longest still bout is 56 s. There is no stress task, so
  a stress call is a false alarm. Sex is scored. Skin is descriptive. The
  rates are in `results/phase2/rai_card/20261201T145733Z/` and
  `docs/phase2/generated/fairness_tables.json`. OSF was not filed. The
  reproduction email was not sent.
- 2026-11-30: **Weeks 13–15 closed.** Card
  `results/phase2/rai_card/20261129T215124Z/`. Llama 3.1 transfer scores are
  on the card. STEP returned HTTP 403. The three uncached models were not
  downloaded; `docs/phase2/model-disk-2026-11-30.md` names the locked blobs.
  OSF is still local because the browser was signed out. The reproduction
  email was not sent. Tags `week-13-done`, `week-14-done`, `week-15-done`.
- 2026-11-29: **Week 12 closed for Llama 3.1.** Both WESAD channels, real,
  deleted, and Gaussian, are in `results/phase2/wesad_llama31/`. Card
  `results/phase2/rai_card/20261129T200129Z/`. Tag `week-12-done`.
  The other three models are still to be downloaded and run.
- 2026-11-28: **Llama grid started, not finished.** Server disk has 4.2 GB
  free, so only the cached Llama-3.1-8B-Instruct is running. A and B are
  single tokens (ids 32 and 33). ECG real E1 macro-F1 is 0.339 against an
  input-matched ceiling of 0.805. The neutral second turn flips every
  letter, and so does a wrong claim. Week 12 is not tagged.
- 2026-11-28: **Week 11 closed.** Docs, runners, hand-computed tests, and a
  constant-client dry run of every runner. The prereg is local and not
  filed. Input-matched ECG ceiling on the dry run (20 permutations) has
  eval macro-F1 0.805, next to the October audit's 0.805. Tag `week-11-done`.
  Week 12 starts in the same execution.
- 2026-11-28: **Weeks 11–15 authorized in one execution.** The user clicked
  build on the professor-pipeline plan. That sentence is the permission the
  week-gate rule asks for, for every week in `docs/plans/phase2-plan.md`.
  QLoRA and the paid API bound are dropped because the professor redirected
  the project. Cross-dataset transfer of the frozen WESAD wrist-BVP prompt
  is Week 13 of that plan. The Phase 2 prereg stays local until the user
  files it. Thermal camera is excluded.
- 2026-10-31: **A6000 `src/` synced.** Copied this machine's `src/` onto
  `~/physio-placebo` at `10.1.45.49`. `vllm_client.py` and `card.py` match
  this repo byte for byte, including the disk snapshot lookup. The server
  worktree still has many deleted tracked files and a few modified tests, so
  it was not pulled. Other users' GPU jobs were left running. Not committed
  on the server.
- 2026-10-31: **Second audit.** The WESAD plot picks A on 99.9% of minutes and
  still ranks stress minutes: AUROC 0.746 [0.643, 0.845], within-subject mean
  0.784 for 11 of 13 people. The MAUS plot point is 0.497, and its interval
  stays undefined because those margins miss the variation gate. The card was
  dropping the real interval whenever the replacement was flat. That recording
  is fixed. Rebuilt card `results/sds_card/20261030T204738Z/` supersedes
  `20261030T151137Z` and differs only in those intervals. The report captions
  match it. The OSF local addendum now says the executed grid ran fp16. The
  A6000 checkout still has the old `src/` and needs a sync before the next GPU
  run. gstack-review of `origin/main...HEAD` found no checklist issues.
  `review/specialists/` is not on disk, so those passes were not run, and
  `slop:diff` is unavailable. Week 11 not started.
- 2026-10-31: **Audit fixes.** Card cache is keyed on the setup, not `id()`.
  Snapshot lookup reads the commit directory when the cache is incomplete
  (`results/eval_grid_rows/20261030T142039Z/provenance_addendum.json`).
  The supervisor report has a ratio section with the two card figures.
  The earlier claim that a full gstack-review had already run was wrong;
  the review of `origin/main...HEAD` ran on this date. Week 11 not started.
- 2026-10-30: **Week 10 closed.** A6000 re-score of real A and C at
  `gpu_memory_utilization` 0.80 (vLLM 0.29's 0.92 would not start; other jobs
  held about 6 GiB). Snapshots: Qwen3-8B `b968826d9c46`, Llama-3.1-8B-Instruct
  `0e9e39f249a1`, Qwen2.5-VL-7B-Instruct `cc594898137f`. The saved run metadata
  says `not-in-hf-cache` because the snapshot is missing LICENSE, README, and
  `.gitattributes`, and IncompleteSnapshotError was treated as an empty cache.
  Sidecar: `results/eval_grid_rows/20261030T142039Z/provenance_addendum.json`.
  Final card `results/sds_card/20261030T151137Z/`.
  Tag `week-10-done` moved on 2026-10-31 onto the audit-fix commit.
  Week 11 not started.
- 2026-10-30: **SDS card built, week not tagged.** Partial card
  `results/sds_card/20261030T110645Z/`: 75 of 100 null cells undefined, 25
  ratios, including values outside [0, 1]. Summary `docs/week10-mvr.md`.
  `week-10-done` waits on `scripts/rescore_real_ac.sh` and a rebuild. The
  analysis addendum is not posted to OSF. Deleted September briefing files
  were restored rather than committed as deletions.
- 2026-10-30: **Read-only audit before the SDS card.** Macro-F1 from the A/B
  argmax mostly tracks how often the model says B: always-A on WESAD is 0.412
  and always-B is 0.230, while the filed chance is the classical permutation
  mean (WESAD 0.419). Qwen WESAD A `bin_mean` Gaussian noise is 0.482
  [0.438, 0.525] against a matched floor of 0.499. Qwen WESAD B Gaussian is
  0.292 (B on 92% of minutes); filed SDS on that rung is about 1.77.
  Saved logprobs say more than the argmax: Qwen WESAD B (i) macro-F1 0.581 but
  AUROC 0.937 (B on 71% of minutes); Llama WESAD B macro-F1 0.278 but AUROC
  0.819; Qwen2.5-VL WESAD C same-activity-other-person macro-F1 0.652, AUROC
  0.794. Real-signal A and C rows were never saved. An adjective-vote baseline
  with no LLM scores WESAD (i) macro-F1 0.736, balanced accuracy 0.778, AUROC
  0.857, above Qwen's 0.581; Spearman(Qwen margin, vote) is 0.84 on WESAD and
  0.88–0.94 on MAUS and CogWear. Per-window IAAFT keeps level and spectrum
  (corr with the real window: `eda_level_mean` and `eda_level_std` 1.000,
  `eda_tonic_mean` 0.998, `resp_amp_mean` 0.933, `hrv_mean_hr` 0.771), so it is
  not an empty null. Paradigms A and C show one channel; HRV-only logreg on
  WESAD is 0.783, not 0.918, and three summary stats of the 128 `bin_mean` ECG
  values score F1 0.786 / AUROC 0.907. MAUS PPG and CogWear BVP prompt vectors
  are about AUROC 0.5. Identical prompts return 2–4 distinct logprobs, so AUROC
  on near-constant cells is spurious. Qwen MAUS (i) 0.485 sits under a matched
  floor of 0.499 (p95 0.519), so P2 "holds" there only under the filed floor.
  Secondary analyses that use these facts are specified in
  `docs/analysis-addendum-2026-10-30.md` and labelled post-registration.
  Macro-F1 SDS stays the primary, filed analysis.
- 2026-10-19: **Week 9 closed.** Original / neutralized / mis-signed on the
  frozen Paradigm B prompts, both text models, three datasets, rows saved.
  Qwen WESAD loses 17% of its above-chance margin when the adjectives go
  (prediction was >50%) and flips 63% of minutes when they reverse
  (prediction was >40%). Qwen MAUS loses the whole margin and flips 71%.
  Qwen CogWear and all Llama original wordings do not clear the permutation
  floor, so the margin prediction is unscored there. SensorLM (iv) not run.
  Panel `results/verbalizer_ablation/panel.json`. Tag `week-09-done`.
- 2026-10-19: **Week 9 started, three wordings only.** Original, neutralized
  (number plus training-fold percentile, no evaluative words), and mis-signed
  (direction words flipped, number unchanged). Same frozen prompt IDs.
  Exemplars use the same wording as the minute being scored. SensorLM stays
  out until a yes.
- 2026-10-14: **Weeks 7–8 closed.** Five null rungs plus the label-preserving
  permutation, on every frozen A/B/C cell. Ledger is LOSO logreg on surrogate
  features. MAUS donor windows at a different sampling rate are resampled
  onto the target length for the prompt; the ledger uses the donor's original
  feature row. Week 9 not started.
- 2026-10-11: **Health-LLM comparison arm, not a week open.** Prompting and
  fine-tuning stay in separate PMData-stress MAE tables. LoRA recipe is
  `configs/healthllm_finetune.lock.yaml` (Appendix A 7B settings, MedAlpaca
  LoRA defaults, deviations written in that file). WESAD grid untouched.
  Weeks 7–8 not started. OSF paragraph is local only (`docs/osf-prereg.md`).
- 2026-09-21: **Week 6 closed.** Paradigm C real-signal eval on the HTI A6000
  (Qwen2.5-VL-7B-Instruct, fp16, instruction 4-shot). Both cells are at chance.
  Do not retune C prompts. Do not start Weeks 7–8 until asked.
- 2026-09-21: **C prompts frozen** from `sweep_vllm_qwen25_vl.json`. Winners:
  instruction 4-shot on WESAD and MAUS. A/B lockfile unchanged (18 cells).
  Do not retune. Eval grid is next.
- 2026-09-21: **Week 6 opened.** Paradigm C is matplotlib line plots of the
  primary channel (WESAD ECG, MAUS PPG) → Qwen2.5-VL-7B-Instruct. A/B lockfile
  stays 18 cells. C freeze is a separate file. No CogWear. No surrogates.
- 2026-09-21: **Weeks 4–5 closed.** Real-signal A/B eval grid on the HTI A6000
  (fp16 vLLM 0.29, `max_model_len` 32768, FlashInfer sampler off). Artifacts
  `results/eval_grid/eval_vllm_{qwen3_8b,llama31_8b}.json`. Do not retune
  frozen prompts. Do not start Week 6 until asked.
- 2026-09-20: **Prompt IDs frozen** from `sweep_vllm_qwen3_8b.json` and
  `sweep_vllm_llama31_8b.json` (4608 scored / 0 failures each). Lockfile
  `configs/frozen_prompts.lock.yaml`. Do not retune. Eval grid is next.
- 2026-09-20: **vLLM 0.29 dropped bitsandbytes.** Prompt-dev sweep uses the same
  HF ids (`Qwen/Qwen3-8B`, later Llama-3.1-8B-Instruct) in fp16 on the A6000
  48GB. OSF Models text not rewritten. 4-bit was a 16GB-card constraint.
- 2026-09-20: Prompt-dev sweep builds Paradigm A bodies for prompt-dev subjects
  only (`n_dev=2`, seed 1337). Split is still computed on the full locked roster.
- 2026-09-20: **Week 4 opened.** First slice is the logprob scorer, A/B tokens,
  three templates, verbalizer (i), and two downsample schemes. No surrogate
  code. No Week 6 plots. GPU grid waits on the prompt sweep.
- 2026-09-20: OSF model-deviation **update verified public** on https://osf.io/62r5t
  (submitted 15:02 UTC, approved). Week 3 closed.
- 2026-09-20: **Fidelity-anchor number obtained.** Zero-shot MedAlpaca-7b on the
  HTI A6000: MAE 2.689 ± 0.038 vs paper 0.76 ± 0.1 (gap +1.929). Report the gap;
  do not change the locked first-number scorer.
- 2026-09-18: Supervisor briefing written for Dr.\ Siddharth
  (`reports/supervisor_briefing_2026-09-18.tex` / `.pdf`): Weeks 1--2 locked
  numbers, OSF URL, three asks (GPU ≥16 GB, SensorLM variant iv, Week-10 format).
- 2026-09-16: **Week 3 opened.** Hardware re-check: M2 Pro, 16 GB unified, 14 GiB free
  disk, no CUDA — MedAlpaca fp16 still impossible here. Zero-shot prompts locked
  without loading weights. Week 3 is not closed.
- 2026-09-16: **Week 2 closed.** MAUS floor locked (tree 0.4815 vs perm p95 0.4534;
  logreg 0.4440 vs p95 0.4129; majority 0.4000). Weak classical signal — SDS validity
  gate likely. Byte-identity registry now includes MAUS.
- 2026-09-16: **Week 1 closed.** MAUS real data ingested (22/22, 1086 windows, 0 feature
  NaNs). Next week is Week 2 (MAUS classical floor only; WESAD/CogWear already locked).
- 2026-09-16: Week-2 byte-identity contract locked (`configs/locked_floors.yaml`,
  `features.matrix`, 6 tests). MAUS still has no raw files under `data/raw/maus/`;
  the IEEE login remains a user action. Fixture-level MAUS prepare→features→floor
  now has a regression test so the real download is mechanical.
- 2026-09-16: **OpenAI API grid abandoned; original vLLM stack restored.** Support (Kristian)
  confirmed ~$2,499 credits remain but do not remove 50 req/day limits. Grid models:
  Qwen3-8B-Instruct, Llama-3.1-8B-Instruct, Qwen2.5-VL-7B-Instruct, 4-bit, logprob scoring.
  Filed OSF still names gpt-4.1 — local addendum in `docs/osf-prereg.md`; user must post the
  same comment on osf.io/62r5t. (User-directed.)
- 2026-08-30 (evening): **Fallback anchor executed up to the API wall.** Their pipeline needed
  3 more patches than planned, all discovered by execution and logged as notes §3.11–13:
  the released generator and inference scripts use incompatible eval schemas (adapter added);
  `set_seed()` is never called (patched in as intended); p12/p13 lack `resting_heart_rate.json`
  upstream and the released code bleeds the previous participant's sensors into their rows
  (patched to a clean skip → 953 usable items vs the paper's implied 1,418; disclosed).
  Eval split locked: 299 items, label dist {1:4, 2:53, 3:186, 4:53, 5:3}, constant-3 MAE
  0.401 on this set. Run died at OpenAI's free-tier 50 req/day cap after 35 items; runner made
  checkpoint/resumable (patch I9); the 35 finished calls were NOT salvaged from the log (tqdm
  carriage returns corrupted the stream; worth $0.05 — clean rerun preferred).
- 2026-08-30: **Grid models swapped** from open-weights (Qwen3-8B, Llama-3.1-8B, Qwen2.5-VL via
  vLLM) to OpenAI dated snapshots **`gpt-4.1-2025-04-14` + `gpt-4.1-mini-2025-04-14`** (vision
  paradigm C via the flagship). Drivers: user holds an OpenAI key, no GPU available, and the
  audited literature (Health-LLM) used OpenAI models — ecological validity. gpt-5.x snapshots
  rejected empirically: no logprob support ("Unsupported parameter", verified 2026-08-30);
  gpt-4.1 pair returns top-20 logprobs with both label tokens present. Logprob scoring rule
  unchanged. Open-weights 8B kept as optional extension if GPU materializes. (User-directed.)
- 2026-08-30: OpenAI key stored in git-ignored `.env` (user-authorized for this project;
  `.gitignore` extended with `.env` — it previously only covered `.venv/`). Key should be
  rotated at semester end since it transited chat.
- 2026-08-30: Anchor fallback is now **viable**: `gpt-3.5-turbo-instruct` (their few-shot
  0.94 ± 0.1 cell) is still served and we now hold a key — both conditions from
  `docs/fidelity-anchor.md` met. MedAlpaca zero-shot remains the primary (GPU-gated).
- 2026-08-27: Skipped gstack office-hours/autoplan for this session — `CURSOR_SEMESTER_AGENT.md`
  + `PROJECT_PLAN.md` are the already-approved plan; user said "get started". (User-directed.)
- 2026-08-27: WESAD windowing 60 s / 30 s stride, stress={2}, non-stress={1,3} (standard WESAD
  binary task; windows cut strictly inside one protocol segment). Config-hashed in
  `configs/windowing.yaml`.
- 2026-08-27: Permutation floor scheme = within-subject label shuffles, full LOSO re-run per
  permutation, n=1000, seed 1337 (`configs/classical_floor.yaml`).
- 2026-08-27: Fidelity anchor = PMData stress, **zero-shot MedAlpaca-7b (MAE 0.76 ± 0.1)**;
  fallback few-shot GPT-3.5 (0.94). Rationale: open weights; their zero-shot GPT-3.5/4 stress
  cells failed ("—"); Gemini-Pro 1.0 retired; zero-shot avoids their few-shot leakage.
  (Agent decision, reversible until prereg filing — flag if you disagree.)
- 2026-08-27: CogWear fetched from PhysioNet **static** zip URL (the on-the-fly
  `get-zip` endpoint reset repeatedly).
- 2026-08-27: Feature code frozen at git `ffb81a7`, `frozen_py_sha256=702d5f37…`.
- 2026-08-27: SensorLM vendored at upstream commit `7d087e9`; Apache-2.0 grant lives in
  upstream README (no root LICENSE file exists upstream); vendor dir excluded from ruff.

## NOT IMPLEMENTED / known gaps
- ~~CogWear loader/windowing/floor~~ RESOLVED 2026-08-27 (per-file download; loader, windows,
  and floor all landed — this line was stale).
- MAUS on real data — **RESOLVED 2026-09-16**.
- ~~Fidelity-anchor reproduction *number*~~ **RESOLVED 2026-09-20**: MAE 2.689 ± 0.038,
  gap +1.929, artifact `results/anchor/medalpaca/server_run/`.
- Verbalizer ablation (Week 9) — **RESOLVED 2026-10-19**. Surrogate cells stay in
  `results/surrogates/eval/`. A/B/C real-signal numbers stay in `results/eval_grid/`.
- Week 10 SDS card — **RESOLVED 2026-10-31**. Final card
  `results/sds_card/20261030T204738Z/`, which supersedes
  `results/sds_card/20261030T151137Z/` and differs only in the recorded real
  AUROC intervals. The earlier directory stays. Real A/C rows
  `results/eval_grid_rows/20261030T142039Z/`.
- Surrogate input-matched ceilings — not fit. Regenerating surrogate windows
  would overwrite locked feature parquets.
- `docs/analysis-addendum-2026-10-30.md` is local. Posting it to OSF is manual
  and has not been done.
- `pip install -e .` required `required_permissions=all` in this sandbox (a `.pth` write);
  fresh-clone install on a second machine still unverified (GPU box required again).
- Health-LLM releases **no evaluation code** (verified 2026-08-27: no `eval/` dir;
  `medalpaca/` = training/inference utilities only). The paper's MAE must be re-implemented
  for the anchor; convention fixed in `docs/fidelity-anchor.md` §2 and disclosed as part of
  the reproduction gap.
