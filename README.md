# Hierarchical Group Activity Recognition in Volleyball

A deep learning and computer vision pipeline for **Group Activity Recognition (GAR)** and **Individual Action Recognition** on the **Volleyball Dataset** (Ibrahim et al., CVPR 2016), built upon the official dataset splits and tracking annotations from [`mostafa-saad/deep-activity-rec`](https://github.com/mostafa-saad/deep-activity-rec).

This repository implements end-to-end multiprocessing data curation pipelines, geometric court-side team separation analysis, spatiotemporal feature extraction, and multi-architecture training workflows.

---

## Table of Contents
- [Project Overview](#project-overview)
- [Dataset & Official Splits](#dataset--official-splits)
- [Data Preprocessing Pipelines](#data-preprocessing-pipelines)
  - [1. Square Context Cropping (`Modified Dataset`)](#1-square-context-cropping-modified-dataset)
  - [2. Letterboxed Square Cropping (`Modified Dataset Padded`)](#2-letterboxed-square-cropping-modified-dataset-padded)
  - [3. Aspect-Stretched Cropping + Box Kinematics (`Modified Dataset Stretched`)](#3-aspect-stretched-cropping--box-kinematics-modified-dataset-stretched)
- [Court-Side Team Separation Analysis](#court-side-team-separation-analysis)
- [Generated Dataset Directory Structure](#generated-dataset-directory-structure)
- [Model Architectures & Training](#model-architectures--training)
- [Experimental Results](#experimental-results)
- [Setup & Usage](#setup--usage)
- [References](#references)

---

## Project Overview

Recognizing collective human activities in sports requires modeling both **individual player dynamics** over time and **inter-player spatial/team interactions** across the court.

Key components engineered in this repository:
1. **Multi-Strategy Tracklet Extraction**: Three parallelized (`ProcessPoolExecutor`) preprocessing pipelines converting raw 720p/1080p video frames and VATIC tracking annotations into standardized $224 \times 224$ spatiotemporal player tracklets.
2. **Temporal Occlusion & Boundary Handling**: Nearest-valid-frame fallback resolution (`is_observed` flagging) for players temporarily marked `lost == 1` or missing in outer frames of the 10-frame temporal window ($t \in [-5, +4]$).
3. **Court-Side Team Partitioning**: Automated Left (`L`) vs. Right (`R`) team separation capped at 6 players per team, validated via quantitative conflict analysis between top-left (`xmin`) and bounding-box center (`center_x`) sorting.
4. **Kinematic Feature Augmentation**: Extraction of normalized spatial coordinates, frame-to-frame velocity deltas, and aspect ratios alongside visual crops.
5. **Automated Multi-Model Training & Evaluation**: Systematic training and evaluation across hierarchical spatiotemporal deep learning models.

---

## Dataset & Official Splits

The pipelines process all **55 videos** from the Volleyball Dataset ($1280 \times 720$ standard HD and $1920 \times 1080$ Full HD for videos `[2, 37, 38, 39, 40, 41, 44, 45]`) using the official split protocol:

| Split | Video IDs | Valid Clips | Player Tracklets | $224 \times 224$ Crops | Skipped Clips |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Train** | `1, 3, 6, 7, 10, 13, 15, 16, 18, 22, 23, 31, 32, 36, 38, 39, 40, 41, 42, 48, 50, 52, 53, 54` (24 videos) | 2,147 | 25,481 | 254,810 | 5 |
| **Validation** | `0, 2, 8, 12, 17, 19, 24, 26, 27, 28, 30, 33, 46, 49, 51` (15 videos) | 1,341 | 15,877 | 158,770 | 0 |
| **Test** | `4, 5, 9, 11, 14, 20, 21, 25, 29, 34, 35, 37, 43, 44, 45, 47` (16 videos) | 1,336 | 15,814 | 158,140 | 1 |
| **Total** | **55 Videos** | **4,824** | **57,172** | **571,720** | **6** |

### Target Labels
- **8 Group Activity Classes**: `l_pass`, `l_set`, `l_spike`, `l_winpoint`, `r_pass`, `r_set`, `r_spike`, `r_winpoint`
- **9 Individual Person Action Classes**: `blocking`, `digging`, `falling`, `jumping`, `moving`, `setting`, `spiking`, `standing`, `waiting`

---

## Data Preprocessing Pipelines

All three preprocessing notebooks extract a **10-frame temporal window** around each annotated keyframe (`before_frames = 5`, `after_frames = 4`, corresponding to $\Delta t \in \{-5, \dots, 0, \dots, +4\}$) and save crops at JPEG quality `95`:

### 1. Square Context Cropping (`Modified Dataset`)
- **Cropping Geometry**: Computes a per-tracklet uniform square side $S = \max\left(16, \lceil 1.08 \times \max(w, h) \rceil\right)$ across all valid frames in the tracklet, centered on $(c_x, c_y)$ with zero-padding when extending beyond image boundaries, then resizes to $224 \times 224$.
- **Strengths**: Preserves natural aspect ratio and includes surrounding court/ball context around the player without geometric distortion.

### 2. Letterboxed Square Cropping (`Modified Dataset Padded`)
- **Cropping Geometry**: Expands each frame's raw bounding box by `8%` (`bbox_pad_ratio = 0.08`), crops strictly within frame bounds, places the patch centered onto a black square canvas of side $\max(c_w, c_h)$, and resizes to $224 \times 224$.
- **Strengths**: Preserves exact player aspect ratio while preventing neighboring players or background clutter from leaking into the horizontal margins.

### 3. Aspect-Stretched Cropping + Box Kinematics (`Modified Dataset Stretched`)
- **Cropping Geometry**: Expands each bounding box by `8%` and directly resizes (stretches) the patch to $224 \times 224$ via bilinear interpolation, maximizing effective pixel resolution of the player's body.
- **Kinematic Metadata**: Augments every frame's `Annotations.txt` with 7 normalized geometric and motion features:
  - `cx_norm`, `cy_norm`: Normalized bounding-box center coordinates
  - `w_norm`, `h_norm`: Normalized bounding-box width and height
  - `dx_norm`, `dy_norm`: Frame-to-frame center displacement (velocity proxy)
  - `aspect_ratio`: Bounding-box width-to-height ratio ($w / h$)

---

## Court-Side Team Separation Analysis

To structure clip tensors consistently into Left (`L`) and Right (`R`) teams (up to `max_players_per_team = 6`), players are sorted horizontally and split at the largest inter-player horizontal gap (if $\text{max\_gap} > 0.05 \times W_{\text{img}}$, otherwise at the image midline $0.5 \times W_{\text{img}}$).

A dedicated diagnostic study evaluated **4,824 clips** comparing sorting by bounding-box top-left (`xmin`) versus bounding-box horizontal center (`center_x`):

| Metric | Count | Percentage |
| :--- | :---: | :---: |
| **Total Clips Evaluated** | 4,824 | 100.00% |
| **Team Assignment Conflicts (`L` $\leftrightarrow$ `R`)** | 34 | 0.70% |
| **Within-Team Slot-Order Swaps Only** | 1,863 | 38.62% |

Using `center_x` eliminates width-induced ordering bias (e.g., wide `digging` or `moving` boxes shifting a player's `xmin` across an adjacent player near the net) and provides physically consistent spatial ordering.

---

## Generated Dataset Directory Structure

Each preprocessing pipeline outputs a clean, self-contained hierarchy ready for PyTorch `Dataset` loading:

```text
<Dataset_Root>/
├── train/
│   └── vid01_fid10535/
│       ├── L/
│       │   ├── 0_pid02/
│       │   │   ├── Images/
│       │   │   │   ├── 0_t-5.jpg
│       │   │   │   ├── ...
│       │   │   │   ├── 5_t0.jpg
│       │   │   │   └── 9_t+4.jpg
│       │   │   └── Annotations.txt
│       │   └── ... (up to 6 players: slots 0..5)
│       └── R/
│           └── ... (up to 6 players: slots 0..5)
├── val/
└── test/
```

Sample `Annotations.txt` format (`Modified Dataset` & `Modified Dataset Padded`):

```text
step dt frame_id img_file is_observed person_action person_idx group_activity group_idx grouping
0 -5 10530 0_t-5.jpg 1 standing 7 l_pass 0 0
...
5 0 10535 5_t0.jpg 1 standing 7 l_pass 0 0
...
9 4 10539 9_t+4.jpg 1 standing 7 l_pass 0 0
```

---

## Model Architectures & Training

> **Note:** Replace or expand the placeholders below with the exact model architectures and hyperparameters from your `auto_train` notebook if needed.

The training notebooks explore multiple spatiotemporal modeling paradigms on top of the curated datasets:
- **Backbone Feature Extractors**: 2D/3D CNN and Vision Transformer backbones pretrained on ImageNet/Kinetics applied across per-player 10-frame tracklets.
- **Temporal & Relational Aggregation**:
  - Temporal modeling (LSTM / GRU / Temporal Pooling) over individual player sequences (`[B, T, N, C]`).
  - Team-level (`L` / `R`) hierarchical pooling and cross-team relational fusion to jointly predict **9-class person actions** and **8-class group activities**.
  - Multimodal fusion incorporating normalized bounding-box kinematics (`cx_norm`, `cy_norm`, `w_norm`, `h_norm`, `dx_norm`, `dy_norm`, `aspect_ratio`) from `Modified Dataset Stretched`.
- **Automated Training Pipeline (`auto_train`)**: End-to-end experiment runner automating dataset selection, hyperparameter scheduling, checkpointing on validation accuracy, and test-set evaluation.

---

## Experimental Results

> **Note:** Insert your exact metrics from the `auto_train` results image into the table below.

### Best Model Performance (`auto_train`)

| Metric | Validation Set | Test Set |
| :--- | :---: | :---: |
| **Group Activity Top-1 Accuracy** | `--.--%` | `--.--%` |
| **Group Activity Macro F1-Score** | `--.--%` | `--.--%` |
| **Individual Person Action Accuracy** | `--.--%` | `--.--%` |

### Ablation Summary Across Dataset Variants
- **`Modified Dataset` (Square Context)**: Preserves local court context around each player.
- **`Modified Dataset Padded` (Letterboxed)**: Isolates individual player silhouettes with zero aspect-ratio distortion.
- **`Modified Dataset Stretched` (+ Kinematics)**: Maximizes spatial resolution per player while supplying explicit trajectory velocity and bounding-box geometry.

---

## Setup & Usage

### 1. Prerequisites

```bash
pip install torch torchvision pillow numpy matplotlib scikit-learn tqdm
```

### 2. Data Preparation
1. Download the **Volleyball Dataset** videos and **VATIC tracking annotations** from [`mostafa-saad/deep-activity-rec`](https://github.com/mostafa-saad/deep-activity-rec).
2. Update `data_root`, `extra_ann_root`, and `output_root` in the configuration dataclass of your chosen preprocessing notebook (`PreprocessConfig` or `StretchPreprocessConfig`).
3. Run the notebook to generate the $224 \times 224$ tracklet dataset across all 55 videos using multi-core CPU workers.

### 3. Training & Evaluation
Run the `auto_train` notebook to execute training, validation checkpointing, and final evaluation on the held-out test split.

---

## References

1. **Ibrahim, M. S., Muralidharan, S., Deng, Z., Vahdat, A., & Mori, G.** (2016). *A Hierarchical Deep Temporal Model for Group Activity Recognition*. In Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR), pp. 1971–1980.
2. **Official Dataset & Baselines Repository**: [mostafa-saad/deep-activity-rec](https://github.com/mostafa-saad/deep-activity-rec)
