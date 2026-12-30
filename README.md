<div align="center">

# NestGate

**Anatomy-Nested Region Learning with Calibrated Tumour-Presence Gating<br>for Leakage-Safe Parotid Tumour Segmentation on MRI**

[![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](#getting-started)
[![nnU-Net](https://img.shields.io/badge/nnU--Net-2.5.1-0B7A75)](https://github.com/MIC-DKFZ/nnUNet)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org)
[![License: MIT](https://img.shields.io/badge/license-MIT-yellow.svg)](LICENSE)
[![Status](https://img.shields.io/badge/manuscript-under%20review-lightgrey)](#citation)

Dhafer G. Honi · Yousef Alswaiti · Laszlo Szathmary

</div>

---

NestGate is a parotid tumour segmentation framework built on the self-configuring **nnU-Net**. It learns the tumour as a
region **nested inside the parotid envelope** and decides, on every slice, whether a tumour is present with a threshold
**calibrated on out-of-fold tumour-free slices**. The repository contains the complete, verified pipeline of the study:
annotation audit, leakage-safe cohort, training, calibration, pre-specified model selection, a test set evaluated once,
and every analysis reported in the manuscript, in one notebook.

<p align="center"><img src="figures/fig1_architecture.png" width="100%" alt="NestGate architecture"></p>
<p align="center"><sub><b>Figure 1.</b> NestGate. Stage 1: 2D nnU-Net encoder–decoder (channels and feature-map size under each encoder stage).
Stage 2: two sigmoid heads supervised with nested regions, envelope R<sub>E</sub> = gland ∪ tumour and tumour R<sub>T</sub> ⊆ R<sub>E</sub>.
Stage 3: top-k presence score with a calibrated threshold λ. Dashed purple: training only.</sub></p>

## Highlights

| | |
|---|---|
| **Held-out test** (24 patients, evaluated once) | patient-level Dice **0.835** [95% CI 0.795–0.872] · tumour detected in **24/24** patients · **1** false alarm on 45 tumour-free slices |
| **Consistency** | development (OOF) 0.818 · validation 0.827 · test 0.835 |
| **Nested regions vs binary target** | 0.826 vs 0.807 patient-level Dice (validation) |
| **Calibrated gate** | halves false alarms (41 → 22 of 223 OOF tumour-free slices) at a cost of 0.004 Dice |
| **Cost** | 0 added parameters · 46.3 M parameters · 417 GFLOPs and 21.2 ms (fp16) per 896 × 1024 patch |
| **Verification** | 71 / 71 automated checks reproduce every number of the manuscript |

## Contents

- [Method](#method)
- [Results](#results)
- [Repository structure](#repository-structure)
- [Getting started](#getting-started)
- [Reproducibility and study integrity](#reproducibility-and-study-integrity)
- [Data availability](#data-availability)
- [Citation](#citation)

## Method

The study proceeds **from the data to the model**. Five contributions are referred to throughout the code and the paper:

| | Contribution | Where |
|---|---|---|
| **C1** | **Annotation audit and leakage screen.** The exported label rasters were spatially mis-registered (malignant tumour Dice 0.140 against the reference drawings when resized directly; 117/217 slices without overlap; 0.98 after a fitted transform). Masks were rebuilt on the native MRI grid with explicit acceptance gates, and the cohort was screened for exact and near-duplicate images across patients. | Stages 1–5 |
| **C2** | **Anatomy-nested region learning.** Two independent sigmoid outputs, envelope $R_E = Y_G \lor Y_T$ and tumour $R_T = Y_T \subseteq R_E$, each trained with soft Dice + BCE and deep supervision. The outputs do not compete at an infiltrative boundary. | Stages 6–7 |
| **C3** | **Calibrated tumour-presence gate.** Slice score $s$ = mean of the $k$ largest tumour probabilities, $k=\max(16, \mathrm{round}(0.00025N))$; final mask $\hat Y = \mathbb{1}[p_T \ge \tau]\cdot \mathbb{1}[s \ge \lambda]$ with $\tau = 0.30$ and $\lambda = s_{(\lceil (n+1)(1-\alpha)\rceil)}$ from $n = 223$ out-of-fold tumour-free slices ($\alpha = 0.10$, rank 202, $\lambda = 0.962$). | Stages 8–9 |
| **C4** | **Pre-specified selection, single test evaluation.** The selection rule between candidates A (Dice + BCE), T (Tversky, β = 0.7) and E (A + T ensemble) was frozen in a protocol file before the comparison; the test set was evaluated once (`TEST_LOCK.json`). | Stages 9–11 |
| **C5** | **Operating-point analysis and error decomposition.** At matched precision the asymmetric loss gives no recall gain; 89% of the missed malignant pixels lie inside the predicted gland with $p_T < 0.01$. | Stage 12 |

<details>
<summary><b>Network and training details</b></summary>

| Item | Setting |
|---|---|
| Framework | nnU-Net v2.5.1, 2D PlainConvUNet (planned automatically) |
| Encoder / decoder | 8 / 7 stages, 32 → 512 channels, 2 × (3 × 3 conv – instance norm – leaky ReLU) per stage, stride-2 downsampling to 7 × 8 |
| Input | 1 channel, z-score; patch 896 × 1024, batch 4 |
| Outputs | $p_E$ (gland ∪ tumour), $p_T$ (tumour), independent sigmoids, deep supervision |
| Optimisation | SGD, Nesterov 0.99, lr 0.01, poly 0.9, weight decay 3 × 10⁻⁵, 150 epochs × 250 iterations, mixed precision |
| Cross-validation | 5 patient-grouped folds (one out-of-fold prediction per training slice) |
| Inference | 5 folds × 4 mirrored passes, mean probabilities, then $\tau$ and $\lambda$ |
| Hardware | NVIDIA RTX 3080 (10 GB), ≈ 3.1 h per fold, peak 7.7 GiB; GPU thermal guard 75 / 70 / 80 °C |

<p align="center"><img src="figures/fig3_stage_detail.png" width="55%" alt="Stage detail"></p>
<p align="center"><sub>(a) Encoder and decoder stages; (b) the tumour-presence score: sorted tumour probabilities of a benign and a tumour-free slice with the top-k window and λ.</sub></p>

</details>

<p align="center"><img src="figures/fig4_data_use_and_selection.png" width="100%" alt="Data use and selection"></p>
<p align="center"><sub><b>Figure 2.</b> (a) Patient-grouped data use: 161 patients split once into training (112, five folds), validation (25) and held-out test (24).
(b) Calibration of the presence threshold on out-of-fold tumour-free slices and the selection rule fixed before the final comparison.</sub></p>

## Results

### Frozen model on development, validation and held-out test data

| Evaluation | Patients | Patient-level Dice [95% CI] | Slice-avg. Dice | Recall | Precision | False alarms | Detected |
|---|---:|---|---:|---:|---:|---:|---:|
| Development (out-of-fold) | 112 | 0.818 | 0.779 | 0.815 | 0.899 | 22 / 223 | 110 / 112 |
| Validation | 25 | 0.827 [0.750, 0.889] | 0.796 | 0.809 | 0.908 | 5 / 52 | 25 / 25 |
| **Held-out test (evaluated once)** | **24** | **0.835 [0.795, 0.872]** | 0.775 | 0.809 | 0.902 | **1 / 45** | **24 / 24** |
| · test, benign | 21 | 0.841 [0.798, 0.880] | 0.777 | 0.826 | 0.894 | 0 / 30 | 21 / 21 |
| · test, malignant | 3 | 0.794 [0.730, 0.885] | 0.760 | 0.687 | 0.952 | 1 / 15 | 3 / 3 |

Patient-level Dice is computed over all slices of a patient (tumour-free slices included), then averaged over patients;
95% CIs are percentile bootstrap intervals over patients (10,000 resamples). Source: [`results/FINAL_TABLE.csv`](results/FINAL_TABLE.csv).

### Comparison with alternative methods (validation, 25 patients, 52 tumour-free slices)

| Model | Slice-avg. Dice ↑ | Patient Dice ↑ | Malignant slice-avg. ↑ | Malignant patient ↑ | False alarms ↓ |
|---|---:|---:|---:|---:|---:|
| SAM ViT-B, full fine-tuning | **0.800** | – | **0.532** | – | 31 / 52 (59.6%) |
| nnU-Net 2D, binary target | 0.778 | 0.807 | 0.388 | 0.431 | 9 / 52 (17.3%) |
| nnU-Net 2D, nested regions | 0.796 | 0.826 | 0.442 | **0.491** | 9 / 52 (17.3%) |
| nnU-Net 2D, nested regions + crop sampling | 0.740 | 0.766 | 0.404 | 0.435 | 9 / 52 (17.3%) |
| **NestGate** | 0.796 | **0.827** | 0.382 | 0.438 | **5 / 52 (9.6%)** |

<p align="center">
<img src="figures/fig5_dice_vs_false_alarms.png" width="42%" alt="Dice versus false alarms">
&nbsp;
<img src="figures/fig10_published_context.png" width="42%" alt="Published context">
</p>
<p align="center"><sub><b>Left:</b> slice-averaged Dice against the false-alarm rate on the validation set; the arrow is the effect of the calibrated gate.
<b>Right:</b> reported tumour Dice of published parotid MRI studies against cohort size (context, not a benchmark).</sub></p>

### Ablation of the gate and the loss (out-of-fold, 112 patients)

| Model | Gate | Patient Dice | Slice-avg. Dice | Recall | Precision | False alarms | Benign | Malignant |
|---|:---:|---:|---:|---:|---:|---:|---:|---:|
| A (Dice + BCE) | – | 0.823 | 0.790 | 0.820 | 0.898 | 41 | 0.833 | 0.753 |
| **A (Dice + BCE), selected** | ✓ | 0.818 | 0.779 | 0.815 | 0.899 | **22** | 0.828 | 0.754 |
| T (Tversky) | – | 0.822 | 0.791 | 0.860 | 0.857 | 38 | 0.829 | 0.778 |
| T (Tversky) | ✓ | 0.817 | 0.782 | 0.855 | 0.858 | 22 | 0.824 | 0.774 |
| E (A + T) | – | 0.823 | 0.795 | 0.859 | 0.862 | 45 | 0.830 | 0.778 |
| E (A + T) | ✓ | 0.816 | 0.780 | 0.851 | 0.863 | 22 | 0.822 | 0.777 |

The gate removed 57 of 1,024 tumour slices (5.6%): small (median 1,290 vs 4,836 pixels), already poorly segmented
(mean slice recall 0.09) and holding 2.2% of the tumour pixels. Under the pre-specified rule A and T tied and the simpler A was frozen.

<p align="center"><img src="figures/fig6_robustness_and_calibration.png" width="92%" alt="Robustness and calibration"></p>
<p align="center"><sub>(a) Patient-level Dice success curves; (b) every patient by evaluation and diagnosis; (c) out-of-fold presence scores with λ; (d) gate trade-off.</sub></p>

### Asymmetric loss versus operating point

At $\tau = 0.30$ the Tversky loss raised malignant patient recall from 0.662 to 0.714 (+5.2 points, 95% CI 4.2–6.3; 15/15
patients improved; exact sign-flip $P = 6.1 \times 10^{-5}$) but lowered pooled precision by 4.1 points. **At matched
precision every recall difference lies within ±0.6 points and every CI contains zero**: the gain is an operating-point
shift, reproduced by a lower threshold of the default model ([`results/matched_precision_T_vs_A.csv`](results/matched_precision_T_vs_A.csv)).

<p align="center"><img src="figures/fig7_loss_vs_operating_point.png" width="92%" alt="Loss versus operating point"></p>

### Failure analysis and tumour burden

Model A missed 12.4% of benign but 29.5% of malignant tumour pixels. For malignant tumours, completely missed slices account
for 3.9% of the reference pixels and boundary misses (≤ 5 px) for 10.2%, whereas missed tumour parts beyond the boundary
account for 14.8%; **89%** of the missed malignant pixels lie inside the predicted parotid envelope and **86%** have
$p_T < 0.01$. The dominant error is confident tumour–gland confusion, which neither thresholds nor loss weighting can recover.
On the test set, predicted and reference tumour burden correlate with Pearson $r = 0.925$.

<p align="center"><img src="figures/fig8_failure_decomposition.png" width="92%" alt="Failure decomposition"></p>
<p align="center"><img src="figures/fig9_tumour_burden_and_size.png" width="92%" alt="Tumour burden and size"></p>

### Computational cost

| Quantity | Value |
|---|---:|
| Trainable parameters (encoder / decoder) | 46.3 M (18.9 M / 27.4 M) |
| FLOPs per 896 × 1024 forward pass | 417 GFLOPs |
| Forward pass, one patch, fp16, RTX 3080 | 21.2 ms |
| Ensemble per slice (5 folds × 4 mirrors, network time) | ≈ 0.42 s |
| Training time per fold / peak memory | ≈ 3.1 h / 7.7 GiB |
| Parameters added by nested regions and gate | 0 |

## Repository structure

```
NestGate/
├── NestGate_Master_Pipeline.ipynb   # the whole study in 16 stages, with explanations (English)
├── code/                            # study code, written byte for byte by the notebook (same files)
│   ├── legacy/                      #   Stage 2 annotation audit · Stage 3 master tables · Stage 4 leakage screen
│   ├── PG23/                        #   Stage 7 training driver, research trainers (A, T), report and error partition
│   ├── PG24/                        #   Stages 9-11 OOF ensemble, gate calibration, selection, validation, test (once)
│   └── exports/                     #   Stage 13 arrays for the manuscript figures
├── results/                         # aggregate results, frozen candidate, protocol, test lock, amendment
├── figures/                         # figures of the manuscript used in this README
├── manuscript_figures/              # scripts that redraw every figure; draw.io sources of the method diagrams
├── docs/REPRODUCIBILITY.md          # stage-by-stage guide, expected checks, folder layout, retraining
├── requirements.txt · CITATION.cff · LICENSE
```

## Getting started

```bash
git clone https://github.com/Dhafer-ML/NestGate.git
cd NestGate
pip install -r requirements.txt          # verification mode (no GPU)
```

Training, prediction and the architecture measurement need an environment with **Python ≥ 3.10, nnU-Net 2.5.1 and PyTorch
with CUDA**. Point the notebook to the study folder (the private data, see below) and run all cells:

```bash
set PG_PROJECT=C:\path\to\study_folder      # Windows   (Linux/macOS: export PG_PROJECT=/path/to/study_folder)
jupyter notebook NestGate_Master_Pipeline.ipynb
```

In the default mode the notebook **does not retrain and never re-evaluates the test set**. It writes the study code into
`./code`, verifies every stored artefact against the manuscript and writes the check table `NESTGATE_CHECKS.csv`
(71 checks; all PASS on the study data). Every optional step prints `DONE` (already executed: skipped and only verified),
`TODO` (outputs missing) or `RUN`; long or irreversible steps run only when their flag is set:

| Flag | Effect |
|---|---|
| `rebuild_alignment`, `rebuild_leakage` | re-run the annotation audit / leakage screen into new `*_REBUILD` folders |
| `train_nestgate` | train A and T, 5 folds each (≈ 31 h on an RTX 3080) into a new run folder |
| `pg24_stages` | OOF ensemble, calibration, selection and validation (skips stages already done) |
| `exports` | re-export the arrays behind the manuscript figures |

See [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) for the expected folder layout and the full stage guide.

## Reproducibility and study integrity

- **Original data are read only.** Rebuilds write to new folders; reference masks are never changed to match a model; file
  names, side and diagnosis are never model inputs.
- **Locked inputs.** All manifests are fingerprinted with SHA-256 and every step refuses to run if a fingerprint changes.
- **Leakage-safe cohort.** Patient-level split; no identical image across splits; one patient with near-identical slices
  to a test patient quarantined (B070); residual near-duplicate screen (maximum foreground SSIM 0.43).
- **Pre-specified selection.** The selection rule was written to [`results/protocol_PG24.json`](results/protocol_PG24.json) before the
  ensemble was evaluated; the frozen candidate is [`results/candidate_PG24.json`](results/candidate_PG24.json).
- **Test evaluated once.** [`results/TEST_LOCK.json`](results/TEST_LOCK.json) stores the SHA-256 of
  [`results/test_summary.csv`](results/test_summary.csv) and of the candidate; the code refuses a second test run.
- **Reported amendment.** The test-input conversion was corrected after validation because its first version did not
  reproduce 3 of 274 validation inputs bit for bit; no test image had been read, and model, thresholds and gate were
  unchanged ([`results/PG24_AMENDMENT.json`](results/PG24_AMENDMENT.json)).
- **Code identity.** The training modules in `code/PG23` match the fingerprints stored by the frozen run, and
  `code/PG24/PG24_final.py` matches the version that evaluated the test set.

**Limitations.** Single institution and scanner; two-dimensional PNG export without DICOM headers (sequence, slice order and
spacing unknown); small malignant subgroup (15 / 3 / 3 patients); reference masks reconstructed from the source drawings
and not re-delineated by an independent radiologist; the validation set was used for earlier development decisions.

## Data availability

The MRI examinations were acquired at the Oral and Maxillofacial Department of the Dental Hospital affiliated with China
Medical University (2015–2023) and are **not public** because they contain patient information. **This repository contains
no images, masks, trained weights or patient-level records**; `.gitignore` blocks them. The images and the curated
patient-level records (audit records, reconstructed masks, split and fold manifests, leakage-screen results) are available
from the corresponding author on reasonable request, subject to institutional approval.

## Citation

The manuscript is under review. Until it is published, please cite the repository:

```bibtex
@misc{honi2026nestgate,
  title  = {NestGate: Anatomy-Nested Region Learning With Calibrated Tumour-Presence Gating
            for Leakage-Safe Parotid Tumour Segmentation on MRI},
  author = {Honi, Dhafer G. and Alswaiti, Yousef and Szathmary, Laszlo},
  year   = {2026},
  note   = {Manuscript under review},
  url    = {https://github.com/Dhafer-ML/NestGate}
}
```

NestGate builds on [nnU-Net](https://github.com/MIC-DKFZ/nnUNet) (Isensee et al., *Nature Methods* 18, 203–211, 2021).

## Licence and contact

Code: [MIT](LICENSE). The study data and trained weights are not covered by the licence.
Correspondence: **Dhafer G. Honi** — [dhafer.honi@inf.unideb.hu](mailto:dhafer.honi@inf.unideb.hu)
