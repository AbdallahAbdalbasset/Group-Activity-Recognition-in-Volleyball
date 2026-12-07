# Hierarchical Group & Individual Activity Recognition in Volleyball
 
A deep learning and computer vision pipeline for **Group Activity Recognition (GAR)** and **Individual Person Action Recognition** on the **Volleyball Dataset**, built on the multi-baseline benchmark repository [`mostafa-saad/deep-activity-rec`](https://github.com/mostafa-saad/deep-activity-rec) (Ibrahim et al., CVPR 2016).
 
The project compares domain-specific spatio-temporal preprocessing strategies (aspect-preserving crops, letterboxed padding, and stretched crops with bounding-box kinematics) together with court-side team partitioning heuristics, and feeds the results into a hierarchical, multi-stage spatio-temporal model.
 
---
 
## Table of Contents
 
- [Overview](#overview)
- [Dataset and Official Splits](#dataset-and-official-splits)
- [Preprocessing Pipeline](#preprocessing-pipeline)
  - [Shared Processing Rules](#shared-processing-rules)
  - [Team Separation Analysis](#team-separation-analysis)
  - [Dataset Variants at a Glance](#dataset-variants-at-a-glance)
  - [Variant A: Square Crops](#variant-a-square-crops)
  - [Variant B: Letterboxed Padding](#variant-b-letterboxed-padding)
  - [Variant C: Stretched Crops with Kinematics](#variant-c-stretched-crops-with-kinematics)
- [Output Format](#output-format)
- [Model and Training](#model-and-training)
- [Results](#results)
- [Repository Structure](#repository-structure)
- [Usage](#usage)
- [References](#references)
 
---
 
## Overview
 
Recognizing collective team activities in sports requires modeling both **individual player dynamics** (posture, motion, local action) and **inter-player interactions** across time.
 
This repository converts the raw Volleyball Dataset and its VATIC player-tracking annotations into structured, tracklet-aligned spatio-temporal data:
 
| Statistic | Value |
| :--- | :---: |
| Match videos | 55 |
| Valid activity clips | 4,824 |
| Player tracklets | 57,172 |
| Player crops (`224 × 224`) | 571,720 |
 
### Label Spaces
 
**Group activities (8 classes):** `l_pass`, `l_set`, `l_spike`, `l_winpoint`, `r_pass`, `r_set`, `r_spike`, `r_winpoint`
(`l_` = left team, `r_` = right team)
 
**Individual person actions (9 classes):** `blocking`, `digging`, `falling`, `jumping`, `moving`, `setting`, `spiking`, `standing`, `waiting`
 
---
 
## Dataset and Official Splits
 
The official 55-video benchmark protocol from [`mostafa-saad/deep-activity-rec`](https://github.com/mostafa-saad/deep-activity-rec) is used. Videos are split at the **video level** to prevent frame leakage between splits.
 
| Split | Videos | Valid Clips | Player Tracklets | `224×224` Crops | Skipped Clips |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Train** | 24 | 2,147 | 25,481 | 254,810 | 5 |
| **Validation** | 15 | 1,341 | 15,877 | 158,770 | 0 |
| **Test** | 16 | 1,336 | 15,814 | 158,140 | 1 |
| **Total** | **55** | **4,824** | **57,172** | **571,720** | **6** |
 
The 4,830 annotated keyframes minus the 6 skipped clips give the 4,824 valid clips.
 
**Video IDs per split**
 
- **Train:** `1, 3, 6, 7, 10, 13, 15, 16, 18, 22, 23, 31, 32, 36, 38, 39, 40, 41, 42, 48, 50, 52, 53, 54`
- **Validation:** `0, 2, 8, 12, 17, 19, 24, 26, 27, 28, 30, 33, 46, 49, 51`
- **Test:** `4, 5, 9, 11, 14, 20, 21, 25, 29, 34, 35, 37, 43, 44, 45, 47`
 
**Video resolutions**
 
- **Full-HD (`1920×1080`), 8 videos:** `2, 37, 38, 39, 40, 41, 44, 45`
- **HD (`1280×720`), 47 videos:** all remaining videos
 
**Temporal window:** each clip has 10 frames (`dt ∈ [-5, +4]`), anchored at the annotated keyframe `dt = 0` (`step = 5`).
 
---
 
## Preprocessing Pipeline
 
### Shared Processing Rules
 
All three dataset builders follow the same rules:
 
- **Parallelism:** multi-process CPU parallelization with `ProcessPoolExecutor` (31 workers).
- **Truncated JPEGs:** recovered with `ImageFile.LOAD_TRUNCATED_IMAGES = True`.
- **Missing frames:** if an outer frame in `[-5, +4]` has `lost == 1` or missing tracking coordinates, it is filled from the nearest valid frame (`resolve_nearest_valid_indices`) and marked `is_observed = 0`.
- **Lost keyframes:** players with `lost == 1` at the keyframe (`dt = 0`) are removed.
- **Team partitioning:** players are split into left/right teams with the `center_x` algorithm (see below).
 
### Team Separation Analysis
 
Left/right team identity (`l_*` vs. `r_*`) is central to the group activity labels. We compared two spatial partitioning algorithms (`partition_teams`) across all **4,824 clips**:
 
| Algorithm | Sort key | Split rule |
| :--- | :--- | :--- |
| **`xmin`** | Top-left bounding-box coordinate `xmin` | Largest horizontal gap (`> 0.05 * img_w`), falling back to `0.5 * img_w`; each side capped at 6 players |
| **`center_x`** | Bounding-box horizontal center `0.5 * (xmin + xmax)` | Largest horizontal gap (`> 0.05 * img_w`); removes the width bias when players lunge, dive, or jump near the net |
 
| Comparison Metric | Count | Share of Dataset |
| :--- | :---: | :---: |
| Total clips evaluated | 4,824 | 100.00% |
| Team assignment conflicts (`L <-> R` boundary flip) | 34 | 0.70% |
| Within-team slot-order swaps only | 1,863 | 38.62% |
 
**Decision:** `center_x` is used in all dataset builders. It resolves net-play ambiguities, for example opposing blockers whose bounding boxes overlap horizontally while their centers stay on their own side of the net.
 
### Dataset Variants at a Glance
 
| | Variant A | Variant B | Variant C |
| :--- | :--- | :--- | :--- |
| **Folder** | `Modified Dataset` | `Modified Dataset Padded` | `Modified Dataset Stretched` |
| **Crop rule** | Per-tracklet square, `1.08×` the max box side | `8%` padded box, letterboxed on a black square | `8%` padded box, resized directly |
| **Aspect ratio** | Preserved | Preserved (black letterbox) | Stretched to fill `224×224` |
| **Extra features** | None | None | 7 box-kinematics features |
| **Build time (31 workers)** | 1602.1 s | 918.5 s | 1409.7 s |
 
### Variant A: Square Crops
 
**Folder:** `Modified Dataset`
 
A single square side is computed per tracklet from all valid frames in the 10-frame window:
 
$$\text{square\_side} = \max\left(16,\ \left\lceil 1.08 \times \max_{t \in \text{valid}} \max(w_t, h_t) \right\rceil\right)$$
 
A centered square patch of that side is extracted (zero-padded where it extends past the frame border) and resized bilinearly to `224 × 224`.
 
- **Pros:** preserves the true human aspect ratio and keeps the spatial scale consistent across all 10 timesteps of a tracklet.
 
### Variant B: Letterboxed Padding
 
**Folder:** `Modified Dataset Padded`
 
Each frame's bounding box is expanded by `8%` (`pad_ratio = 0.08`) and clamped to the image boundaries. The `(cw × ch)` player region is cropped, centered on a black square canvas of side `max(cw, ch)`, and resized to `224 × 224`.
 
- **Pros:** no aspect-ratio distortion, and no extra horizontal background or neighboring players pulled in at the net.
 
### Variant C: Stretched Crops with Kinematics
 
**Folder:** `Modified Dataset Stretched`
 
Each bounding box is expanded by `8%` (`pad_ratio = 0.08`), clamped to the frame, and resized directly to `224 × 224` (bilinear), so the player fills the whole input.
 
Seven normalized features per timestep are appended to each tracklet's `Annotations.txt`:
 
| Feature | Description |
| :--- | :--- |
| `cx_norm`, `cy_norm` | Normalized bounding-box center (`[0, 1]`) |
| `w_norm`, `h_norm` | Normalized bounding-box width and height (`[0, 1]`) |
| `dx_norm`, `dy_norm` | Frame-to-frame normalized center velocity (Δx, Δy) |
| `aspect_ratio` | Raw box aspect ratio `w / h`, which helps separate jumping from diving or falling postures |
 
---
 
## Output Format
 
Every variant uses the same layout, organized by split, clip (`vid{XX}_fid{YYYYY}`), court side (`L` / `R`), and team slot (`0`–`5`, ordered left to right):
 
```text
<variant>/                      # Modified Dataset | Modified Dataset Padded | Modified Dataset Stretched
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
│       │   └── ...             # up to 6 players per side
│       └── R/
│           └── ...             # up to 6 players per side
├── val/
└── test/
```
 
### `Annotations.txt`
 
Standard format (Variants A and B):
 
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
```
 
| Column | Meaning |
| :--- | :--- |
| `step` | Frame index inside the 10-frame window (`0`–`9`; the keyframe is `5`) |
| `dt` | Offset from the keyframe (`-5` to `+4`) |
| `frame_id` | Absolute frame number in the source video |
| `img_file` | Crop file name in `Images/` |
| `is_observed` | `1` = tracked frame, `0` = filled from the nearest valid frame |
| `person_action` | Individual action label (9 classes) |
| `group_activity` | Group activity label (8 classes) |
 
In `Modified Dataset Stretched`, each row additionally ends with `cx_norm cy_norm w_norm h_norm dx_norm dy_norm aspect_ratio`.
 
---
 
## Model and Training
 
Training is done in [`training/auto_train.ipynb`](training/auto_train.ipynb), which handles model training, hyperparameter tuning, and evaluation.
 
**Model inputs**
 
| Stream | Shape | Notes |
| :--- | :--- | :--- |
| Visual | `(B, 2 teams, 6 players, 10 frames, 3, 224, 224)` | Player crops |
| Kinematic (Variant C only) | `(B, 2 teams, 6 players, 10 frames, 7)` | Box-kinematics features |
| Validity mask | `is_observed` | `1` = tracked, `0` = imputed |
 
**Hierarchical stages**
 
1. **Player-level spatial features:** a backbone encodes each `224 × 224` player crop (optionally fused with the normalized box coordinates and velocities).
2. **Temporal tracklet modeling:** a sequence model runs over the 10-frame window (`t-5` to `t+4`) and produces per-player temporal embeddings and action logits (9 classes).
3. **Team- and scene-level aggregation:** the 6 left-court (`L`) and 6 right-court (`R`) player representations are pooled to classify the group activity (8 classes).
 
**Objective:** joint cross-entropy over group activity (8 classes) and individual person action (9 classes).
 
> **TODO:** fill in the exact backbone, temporal head, and hyperparameters used in `auto_train.ipynb`.
 
---
 
## Results
 
> **TODO:** fill in the values from `auto_train.ipynb` and add the confusion matrices / per-class F1 figures.
 
| Dataset Variant | Backbone and Temporal Head | Person Action Acc. (%) | Group Activity Acc. (%) |
| :--- | :--- | :---: | :---: |
| A: `Modified Dataset` | TBD | TBD | TBD |
| B: `Modified Dataset Padded` | TBD | TBD | TBD |
| C: `Modified Dataset Stretched` (+ kinematics) | TBD | TBD | TBD |
 
---
 
## Repository Structure
 
```text
├── preprocessing/
│   ├── build_modified_dataset.ipynb            # Variant A: 1.08x square crops
│   ├── build_modified_dataset_padded.ipynb     # Variant B: 8% padded black-square letterbox
│   ├── build_modified_dataset_stretched.ipynb  # Variant C: 8% padded stretched crops + 7 box features
│   └── team_separation_analysis.ipynb          # xmin vs. center_x team-splitting comparison
├── training/
│   └── auto_train.ipynb                        # Training, hyperparameter tuning, evaluation
└── README.md
```
 
---
 
## Usage
 
1. Download the Volleyball Dataset and its VATIC tracking annotations (see the [`deep-activity-rec`](https://github.com/mostafa-saad/deep-activity-rec) repository).
2. Run the notebooks in `preprocessing/` to build the variant(s) you want, pointing them at your copy of the raw data.
3. Run `training/auto_train.ipynb` on the generated dataset.
 
---
 
## References
 
1. M. S. Ibrahim, S. Muralidharan, Z. Deng, A. Vahdat, and G. Mori. *A Hierarchical Deep Temporal Model for Group Activity Recognition.* CVPR 2016. Code and baselines: [`github.com/mostafa-saad/deep-activity-rec`](https://github.com/mostafa-saad/deep-activity-rec).
2. **Volleyball Dataset:** 55 videos, 4,830 annotated frames, 8 group activity classes, 9 individual action classes, with VATIC player tracklets (introduced in the paper above).
 
