# Reproducibility guide

This guide explains how the notebook `NestGate_Master_Pipeline.ipynb` reproduces and verifies the study, which folders it
expects, and how to retrain. Patient data are not part of the repository; the guide applies to the private study folder.

## 1. Expected study folder

The notebook finds the study folder automatically when it is opened inside it; otherwise set `PG_PROJECT`.

```
<study folder>/
├── DATASET PG/                         original export (benign PG, malignant PG, NORMAL PG; IMAGE, LABEL, DRAW IMAGE) - read only
├── CORRECT_DATA_FULL/                  Stage 2: reconstructed masks + QC/FULL_COHORT_AUDIT.csv, QC/SLICES_MASTER.csv
├── DATASET_PG_LEAKAGE_SAFE/            Stage 4: model-ready folders (full, verified_only) + LEAKAGE_REPORT.json
├── parotid_patientlevel_locked_v2/
│   └── fd1bee3cb3e9_quarantine_B070_.../verified_only/   Stage 5: locked manifests (SHA-256 fingerprinted)
├── parotid_nnunet_v21_full/cohort_v2_verified/
│   ├── nnUNet/raw/Dataset703_PGTumourRegions/            labels 0 background, 1 gland, 2 tumour; regions envelope {1,2}, tumour {2}
│   ├── nnUNet/raw/Dataset702_PGTumourBinary/             binary comparison
│   ├── nnUNet/preprocessed/...                           plans, splits_final.json (= locked OOF folds)
│   ├── nnUNet/results/...                                comparison arms N0 / N1 / N2
│   └── stage1_summary.csv                                comparison results (Table 4)
├── PG23runs/T01/                       frozen NestGate run
│   ├── protocol.json, cases.json, code/, lib/            run protocol, code fingerprints, private nnU-Net copy
│   ├── results/Dataset703_PGTumourRegions/PG23{A,T}__nnUNetPlans__2d/fold_{0..4}/   checkpoints + verified.json + OOF maps
│   └── PG24/                           protocol, candidate, *_slices.csv, *_summary.csv, TEST_LOCK.json, amendment, exports
├── parotid_novelty_benchmark_v21/      SAM ViT-B comparison (stage1_matched_summary.csv)
└── parotid_patientlevel_preflight/     residual duplicate screen (B070 quarantine evidence)
```

## 2. Stages of the notebook

| Stage | What it does | Default | Key checks |
|---|---|---|---|
| 0 | settings, helpers, environment | run | – |
| 1 | inventory of the original export | verify | 2,110 slices; 171 patients (150 benign, 21 malignant) |
| 2 | annotation audit and mask reconstruction (C1) | verify | 1,785 verified slices / 162 patients; malignant direct-resize Dice 0.140, 117 without overlap; fitted ≥ 0.98 |
| 3 | master tables and patient-level split | verify | each patient in one split and one fold |
| 4 | leakage screen and model-ready folders (C1) | verify | report passed (L3 resolved by the Stage 5 quarantine) |
| 5 | locked Cohort V2 | verify | five manifest fingerprints; 1,772 slices / 161 patients; 1,247/112 · 274/25 · 251/24; B070 absent |
| 6 | nnU-Net datasets, plan, folds, comparison methods | verify | labels = reconstructed masks (1,247 slices); patch 896 × 1024, batch 4; folds = locked OOF folds; Table 4 values |
| 7 | training code (C2) | verify | protocol (150 epochs, 5 folds, seed 20261228); code fingerprints; 10 checkpoint fingerprints |
| 8 | architecture | compute | 46.3 M parameters; ≈ 417 GFLOPs per patch |
| 9 | OOF calibration and pre-specified selection (C3, C4) | verify | model A; λ = 0.9618005 (rank 202 of 223) recomputed; OOF Dice 0.818; false alarms 22 / 41 (gated / ungated) |
| 10 | validation | verify | patient-level Dice 0.827 [0.750, 0.889]; 5 / 52 false alarms |
| 11 | held-out test (evaluated once) | verify only | summary and candidate unchanged since the lock; Dice 0.835 [0.795, 0.872]; 1 / 45; 24 / 24 |
| 12 | analyses (C5) | compute | gate cost 57 / 1,024; recall 0.662 → 0.714; matched-precision CIs contain zero; failure decomposition 12.4 / 29.5 / 89 / 86; Pearson r 0.925 |
| 13 | exports for figures | optional | – |
| 14 | check table `NESTGATE_CHECKS.csv` | run | 71 PASS on the study data |
| 15 | copy the study into a clean folder | optional | `MANIFEST_SHA256.csv` |

## 3. Retraining

Retraining reproduces the protocol, not bit-identical weights (asynchronous data loading and GPU kernels are
non-deterministic). The frozen run `T01` is the reference and is never overwritten.

1. Set `RUN['train_nestgate'] = True` and a new `RUN_ID` in the settings cell, or run directly:
   ```
   cd code/PG23
   set PG_PROJECT=<study folder>
   python -u run.py --train --arm T --id R01
   ```
   The driver checks the locked manifests, plan, folds and labels, freezes `protocol.json`, trains A and T on the five
   folds under the GPU thermal guard (pause 75 °C, resume 70 °C, stop 80 °C) and fingerprints every final checkpoint.
   Re-running the command resumes an interrupted run.
2. OOF ensemble, calibration, selection and validation: `python PG24_final.py --oof` then `--validation`
   (with `code/PG23` on `PYTHONPATH`). Each stage skips itself when its results exist.
3. The test stage (`--test`) runs only once per run folder and writes `TEST_LOCK.json`.

If the nnU-Net preprocessed arrays were removed to save space, recreate them first with
`nnUNetv2_plan_and_preprocess -d 703 -c 2d` in the study's nnU-Net environment.

## 4. Redrawing the manuscript figures

`manuscript_figures/scripts` redraws every figure from the result tables and the exported arrays
(`make_from_export.py`, `make_diagrams.py`, `make_figures.py`). The per-patient tables and image arrays they read are private
and are available on request; the method diagrams are also provided as editable draw.io files in `manuscript_figures/drawio`.
