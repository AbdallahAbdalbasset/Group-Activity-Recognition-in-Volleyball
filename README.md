# Hierarchical Group & Individual Activity Recognition in Volleyball

A deep learning and computer vision pipeline for **Group Activity Recognition (GAR)** and **Individual Person Action Recognition** on the **Volleyball Dataset**, built upon the multi-baseline benchmark repository [`mostafa-saad/deep-activity-rec`](https://github.com/mostafa-saad/deep-activity-rec) (Ibrahim et al., CVPR 2016 / TPAMI).

This project explores domain-specific spatio-temporal preprocessing strategies—comparing aspect-preserving crops, letterboxed padding, stretched crops with bounding-box kinematics, and court-side team partitioning heuristics—paired with hierarchical multi-stage spatio-temporal neural architectures.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Dataset & Official Splits](#dataset--official-splits)
- [Data Processing & Feature Engineering](#data-processing--feature-engineering)
  - [1. Court-Side Team Separation Analysis (`xmin` vs. `center_x`)](#1-court-side-team-separation-analysis-xmin-vs-center_x)
  - [2. Variant A: Aspect-Preserving Square Crops (`Modified Dataset`)](#2-variant-a-aspect-preserving-square-crops-modified-dataset)
  - [3. Variant B: Letterboxed Black-Square Padding (`Modified Dataset Padded`)](#3-variant-b-letterboxed-black-square-padding-modified-dataset-padded)
  - [4. Variant C: Direct 224×224 Stretch + Box Kinematics (`Modified Dataset Stretched`)](#4-variant-c-direct-224224-stretch--box-kinematics-modified-dataset-stretched)
  - [Generated Directory Structure & Annotation Schema](#generated-directory-structure--annotation-schema)
- [Model Architecture & Training Pipeline](#model-architecture--training-pipeline)
- [Experimental Results](#experimental-results)
- [Repository Structure](#repository-structure)
- [References & Acknowledgments](#references--acknowledgments)

---

## Project Overview

Recognizing collective team activities in sports requires modeling both **individual player dynamics** (posture, motion trajectory, local action) and **inter-player spatial/team interactions** across time.

In this repository, the raw Volleyball Dataset and its VATIC player tracking annotations are transformed into structured, tracklet-aligned spatio-temporal tensors across **55 match videos**, **4,824 valid activity clips**, **57,172 player tracklets**, and **571,720 player crops** (`224 × 224`)[cite: 1, 2, 3].

### Target Label Spaces

* **Group Activities (8 classes):**
  `l_pass`, `l_set`, `l_spike`, `l_winpoint`, `r_pass`, `r_set`, `r_spike`, `r_winpoint` (`l_` = Left team, `r_` = Right team)[cite: 1, 2, 3]
* **Individual Person Actions (9 classes):**
  `blocking`, `digging`, `falling`, `jumping`, `moving`, `setting`, `spiking`, `standing`, `waiting`[cite: 1, 2, 3]

---

## Dataset & Official Splits

Following the official 55-video benchmark protocol from [`mostafa-saad/deep-activity-rec`](https://github.com/mostafa-saad/deep-activity-rec), videos are partitioned strictly at the video level to prevent data leakage across frames[cite: 1, 2, 3]:

| Split | Video IDs | Video Count | Valid Clips | Player Tracklets | `224×224` Crops | Skipped Clips |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Train** | `1, 3, 6, 7, 10, 13, 15, 16, 18, 22, 23, 31, 32, 36, 38, 39, 40, 41, 42, 48, 50, 52, 53, 54` | 24 | 2,147 | 25,481 | 254,810 | 5 |
| **Validation** | `0, 2, 8, 12, 17, 19, 24, 26, 27, 28, 30, 33, 46, 49, 51` | 15 | 1,341 | 15,877 | 158,770 | 0 |
| **Test** | `4, 5, 9, 11, 14, 20, 21, 25, 29, 34, 35, 37, 43, 44, 45, 47` | 16 | 1,336 | 15,814 | 158,140 | 1 |
| **Total** | **All 55 Videos** (`8` Full-HD `1920×1080` + `47` HD `1280×720`) | **55** | **4,824** | **57,172** | **571,720** | **6** |[cite: 1, 2, 3]

* **Full-HD (`1920×1080`) Videos:** `2, 37, 38, 39, 40, 41, 44, 45`[cite: 1, 2, 3]
* **Standard HD (`1280×720`) Videos:** All remaining 47 videos[cite: 1, 2, 3]
* **Temporal Window:** 10 frames per clip (`dt ∈ [-5, +4]`), anchored at the annotated keyframe `dt = 0` (`step = 5`)[cite: 1, 2, 3].

---

## Data Processing & Feature Engineering

All preprocessing pipelines are implemented with multi-process CPU parallelization (`ProcessPoolExecutor` across 31 workers), JPEG truncation recovery (`ImageFile.LOAD_TRUNCATED_IMAGES = True`), and **nearest-valid-neighbor imputation** (`resolve_nearest_valid_indices`) whenever an outer frame in `[-5, +4]` has `lost == 1` or missing tracking coordinates[cite: 1, 2, 3]. Players marked `lost == 1` at the keyframe (`dt = 0`) are filtered out[cite: 1, 2, 3].

### 1. Court-Side Team Separation Analysis (`xmin` vs. `center_x`)

Because left-vs-right team identity (`l_*` vs. `r_*`) is central to group activity labels, we conducted a quantitative study across all **4,824 clips** comparing two spatial partitioning algorithms (`partition_teams`)[cite: 4]:

* **Algorithm 1 (`xmin`):** Sorts players by top-left bounding box coordinate `xmin` and splits at the largest horizontal gap (`> 0.05 * img_w`, falling back to `0.5 * img_w`), capping each side at 6 players[cite: 1, 4].
* **Algorithm 2 (`center_x`):** Sorts players by horizontal bounding-box center `0.5 * (xmin + xmax)` and splits at the largest horizontal gap (`> 0.05 * img_w`), eliminating width bias when players lunge, dive, or jump near the net[cite: 1, 4].

| Comparison Metric | Count | Percentage of Dataset |
| :--- | :---: | :---: |
| **Total Clips Evaluated** | 4,824 | 100.00% |
| **Team Assignment Conflicts (`L <-> R` boundary flip)** | 34 | 0.70% |
| **Within-Team Slot-Order Swaps Only** | 1,863 | 38.62% |[cite: 4]

Using `center_x` resolves net-play boundary ambiguities (e.g., opposing blockers whose bounding boxes overlap horizontally while their centers remain on their respective sides of the net) and was adopted across all dataset builders[cite: 1, 2, 3, 4].

---

### 2. Variant A: Aspect-Preserving Square Crops (`Modified Dataset`)

* **Cropping Geometry:** Computes a consistent per-tracklet square side across all valid frames in the 10-frame window:
  $$\text{square\_side} = \max\left(16,\ \left\lceil 1.08 \times \max_{t \in \text{valid}} \max(w_t, h_t) \right\rceil\right)$$
  and extracts a centered square patch (zero-padded if extending outside frame borders) resized bilinearly to `224 × 224`[cite: 1].
* **Pros:** Preserves true human aspect ratio and keeps spatial scale consistent across all 10 timesteps of a player's tracklet[cite: 1].
* **Build Time:** `1602.1s` across 31 CPU workers[cite: 1].

---

### 3. Variant B: Letterboxed Black-Square Padding (`Modified Dataset Padded`)

* **Cropping Geometry:** Expands each frame's bounding box by `8%` (`pad_ratio = 0.08`) clamped to image boundaries, crops the `(cw × ch)` player region without pulling in extra horizontal background/adjacent players, centers it onto a black square canvas of side `max(cw, ch)`, and resizes to `224 × 224`[cite: 2].
* **Pros:** Eliminates aspect-ratio distortion while avoiding background clutter from neighboring players at the net[cite: 2].
* **Build Time:** `918.5s` across 31 CPU workers[cite: 2].

---

### 4. Variant C: Direct 224×224 Stretch + Box Kinematics (`Modified Dataset Stretched`)

* **Cropping Geometry:** Expands each bounding box by `8%` (`pad_ratio = 0.08`), clamps to frame bounds, and directly resizes (`224 × 224` bilinear) so the player fills the entire spatial receptive field[cite: 3].
* **Engineered Box Kinematics:** Appends **7 normalized spatial & motion features** per timestep directly into each tracklet's `Annotations.txt`[cite: 3]:
  * `cx_norm`, `cy_norm`: Normalized bounding-box center coordinates (`[0, 1]`)[cite: 3]
  * `w_norm`, `h_norm`: Normalized bounding-box width and height (`[0, 1]`)[cite: 3]
  * `dx_norm`, `dy_norm`: Frame-to-frame normalized center velocity ($\Delta x_t, \Delta y_t$)[cite: 3]
  * `aspect_ratio`: Raw bounding-box aspect ratio ($w / h$, capturing jumping vs. diving/falling postures)[cite: 3]
* **Build Time:** `1409.7s` across 31 CPU workers[cite: 3].

---

### Generated Directory Structure & Annotation Schema

Each preprocessed dataset variant follows a deterministic hierarchical layout partitioned by split, clip (`vid{XX}_fid{YYYYY}`), court side (`L` / `R`), and left-to-right team slot (`0`–`5`)[cite: 1, 2, 3]:

```text
Modified Dataset [| Padded | Stretched]/
├── train/
│   └── vid01_fid10535/
│       ├── L/
│       │   ├── 0_pid02/
│       │   │   ├── Images/
│       │   │   │   ├── 0_t-5.jpg
│       │   │   │   ├── ...
│       │   │   │   ├── 5_t0.jpg
│       │   │   │   ├── ...
│       │   │   │   └── 9_t+4.jpg
│       │   │   └── Annotations.txt
│       │   └── ... (up to 6 players per side)
│       └── R/
│           └── ... (up to 6 players per side)
├── val/
└── test/
```[cite: 1, 2, 3]

#### Sample `Annotations.txt` (Standard Format)
```text
step dt frame_id img_file is_observed person_action person_idx group_activity group_idx grouping
0 -5 10530 0_t-5.jpg 1 standing 7 l_pass 0 0
1 -4 10531 1_t-4.jpg 1 standing 7 l_pass 0 0
2 -3 10532 2_t-3.jpg 1 standing 7 l_pass 0 0
3 -2 10533 3_t-2.jpg 1 standing 7 l_pass 0 0
4 -1 10534 4_t-1.jpg 1 standing 7 l_pass 0 0
5 0 10535 5_t0.jpg 1 standing 7 l_pass 0 0
6 1 10536 6_t+1.jpg 1 standing 7 l_pass 0 0
7 2 10537 7_t+2.jpg 1 standing 7 l_pass 0 0
8 3 10538 8_t+3.jpg 1 standing 7 l_pass 0 0
9 4 10539 9_t+4.jpg 1 standing 7 l_pass 0 0
```[cite: 1, 2]

*(In `Modified Dataset Stretched`, each row additionally includes `cx_norm cy_norm w_norm h_norm dx_norm dy_norm aspect_ratio`.)*[cite: 3]

---

## Model Architecture & Training Pipeline

*(Note: The `auto_train` notebook and evaluation results `.png` were referenced in the prompt description; below is the structured template reflecting the exact data pipeline inputs—please paste or attach the `auto_train` notebook / results screenshot if you would like the exact layer dimensions, backbone names, and final Test/Val metrics populated verbatim.)*

* **Input Tensor Representation:**
  * Visual Stream: `(B, 2 Teams, 6 Players, 10 Frames, 3, 224, 224)`[cite: 1, 2, 3]
  * Kinematic Stream (Stretched Variant): `(B, 2 Teams, 6 Players, 10 Frames, 7)`[cite: 3]
  * Validity Mask: `is_observed` (`1` for tracked frames, `0` for nearest-neighbor imputed frames)[cite: 1, 2, 3]
* **Hierarchical Modeling Stages:**
  1. **Player-Level Spatial Feature Extraction:** CNN/ViT backbone encoding each `224 × 224` player crop (optionally fused with normalized box coordinates & velocities)[cite: 1, 2, 3].
  2. **Temporal Tracklet Modeling:** Sequence modeling (LSTM / GRU / Temporal Transformer) across the 10-frame window (`t-5` to `t+4`) producing per-player action logits (9 classes) and temporal embeddings[cite: 1, 2, 3].
  3. **Team-Level & Scene-Level Relational Aggregation:** Pooling/attention across the 6 left-court (`L`) and 6 right-court (`R`) player representations to classify the 8-class group activity[cite: 1, 2, 3].
* **Multi-Task Objective:** Joint cross-entropy optimization over **Group Activity (8 classes)** and **Individual Person Action (9 classes)**[cite: 1, 2, 3].

---

## Experimental Results

*Attach or share the `auto_train` notebook and results `.png` to fill in the exact validation/test accuracy, per-class F1 scores, and confusion matrix values.*

| Experiment / Dataset Variant | Backbone & Temporal Head | Person Action Acc (%) | Group Activity Acc (%) | Notes |
| :--- | :--- | :---: | :---: | :--- |
| `Modified Dataset` (Square Context Crop, 1.08×) | *Pending `auto_train` file* | — | — | Preserves aspect ratio & temporal scale[cite: 1] |
| `Modified Dataset Padded` (8% Pad + Letterbox) | *Pending `auto_train` file* | — | — | Black square letterbox, zero background bleed[cite: 2] |
| `Modified Dataset Stretched` (8% Pad + 7D Kinematics) | *Pending `auto_train` file* | — | — | Full-crop resolution + `(cx, cy, w, h, dx, dy, ar)`[cite: 3] |

---

## Repository Structure

```text
├── preprocessing/
│   ├── build_modified_dataset.ipynb            # Variant A: 1.08x temporal-max square crops
│   ├── build_modified_dataset_padded.ipynb     # Variant B: 8% padded black-square letterbox crops
│   ├── build_modified_dataset_stretched.ipynb  # Variant C: 8% padded stretched crops + 7D box kinematics
│   └── team_separation_analysis.ipynb          # Quantitative comparison of xmin vs. center_x team splitting
├── training/
│   └── auto_train.ipynb                        # Automated model training, hyperparameter tuning & evaluation
└── README.md
```[cite: 1, 2, 3, 4]

---

## References & Acknowledgments

1. **Base Repository & Benchmark Baselines:** Mostafa S. Ibrahim, Srikanth Muralidharan, Zhiwei Deng, Arash Vahdat, and Greg Mori. *A Hierarchical Deep Temporal Model for Group Activity Recognition*, CVPR 2016 — [`github.com/mostafa-saad/deep-activity-rec`](https://github.com/mostafa-saad/deep-activity-rec).
2. **Dataset:** The Volleyball Dataset (55 videos, 4,830 annotated frames, 8 group activity classes, 9 individual action classes, and VATIC player tracklets).
