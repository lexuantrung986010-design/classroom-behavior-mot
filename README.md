# Classroom Student Behavior Detection & Multi-Object Tracking (MOT)

An end-to-end Computer Vision pipeline for classroom student behavior detection and multi-object tracking, progressing from dataset curation and detector benchmarking (**YOLO26n** vs. **RT-DETRv4-S**) to a custom online hybrid tracker (**Byte-BoT Static**) tailored for fixed-camera classrooms.

## Repository Contents
- [`01_yolo26n_5class_baseline_eda.ipynb`](01_yolo26n_5class_baseline_eda.ipynb) — Strict 5-class dataset filtering (Roboflow), YOLO26n baseline training (100 epochs), and bounding-box area EDA analyzing small-object scale bottlenecks.
- [`02_rtdetrv4_scb3_6class_train.ipynb`](02_rtdetrv4_scb3_6class_train.ipynb) — 6-class SCB-Dataset3 COCO dataset validation, two-stage RT-DETRv4-S training (132 epochs), and direct PyTorch framework patches (`det_solver.py`, `hybrid_encoder.py`).
- [`03_yolo26n_6class_train.ipynb`](03_yolo26n_6class_train.ipynb) — COCO-to-YOLO invalid bounding-box repair, train/val split integrity checks, and YOLO26n 6-class training.
- [`04_byte_bot_static_mot_benchmark.ipynb`](04_byte_bot_static_mot_benchmark.ipynb) — Custom `ByteBoTStaticTracker` implementation and 4-baseline MOT benchmark with zero offline post-processing.
- [`BYTE_BOT_STATIC_BASELINE/`](BYTE_BOT_STATIC_BASELINE/) — Exported tracker YAML config, CSV/JSON benchmark summaries, per-frame tracking CSV logs, and side-by-side comparison video.

---

## 1. Object Detection Experiments

| Stage | Model | Dataset / Classes | Model Scale | Best Epoch | mAP@50 | mAP@50:95 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **Baseline & EDA** | YOLO26n | Roboflow Strict (5 classes, 4,114 imgs) | 2.38M params / 5.3 GFLOPs | #86 / 100 | 81.48% | 54.62% |
| **High-Accuracy Detector** | RT-DETRv4-S | SCB-Dataset3 COCO (6 classes, 5,686 imgs) | 10.18M params / 24.84 GFLOPs | #128 / 132 | **87.90%** | **71.22%** |
| **MOT Detector** | YOLO26n | SCB-Dataset3 YOLO (6 classes, 5,686 imgs) | 5.22 MB weights | #143 / 163 | 85.65% | 65.54% |

### Key Technical Details
- **Data Curation & Box Repair:** Bounding-box area statistics on the 5-class baseline (`Focused`, `Raising_Hand`, `Distracted`, `Sleeping`, `Using_Phone`) showed that over 91% of `Focused` and `Distracted` instances occupy `<1%` of image area. For the 6-class SCB-Dataset3 split (`Raise_hand`, `Read`, `Write`, `OnPhone`, `Bow_head`, `Sleep` — 4,518 train / 1,168 val images), automated repair normalized negative-width boxes, dropped 4 unrecoverable annotations, and verified zero train/val filename overlap.
- **RT-DETRv4 Framework Patching:** Patched Stage-2 `last_epoch` tracking and checkpoint saving in `det_solver.py` and fixed a CPU/GPU device/dtype mismatch for `pos_embed` in `hybrid_encoder.py` to complete AMP + EMA training on NVIDIA Tesla T4.

---

## 2. Custom Hybrid Tracker (`ByteBoTStaticTracker`)

In static classroom cameras, ByteTrack can drop tracks during brief occlusions, while BoT-SORT's Global Motion Compensation (GMC) adds noticeable compute overhead (~16 ms/frame) despite zero camera motion. `ByteBoTStaticTracker` extends Ultralytics `BOTSORT` online with **no offline post-processing**:
- **Static-Camera Tuning:** Disables GMC (`gmc_method: none`) and ReID while retaining BoT-SORT's XYWH Kalman filter.
- **Velocity Damping (`vel_damp = 0.50`):** Dampens velocity on `lost_stracks` (`mean[4]`, `mean[5]`) to curb drift during short occlusions.
- **DIoU Distance Cost (`diou_beta = 0.20`):** Combines `1 - IoU` with normalized center-distance penalty (`rho2 / c2`) for tighter box center alignment.
- **Buffer & Low-Score Thresholds:** Sets `track_buffer=60` and `track_low_thresh=0.05`.

### MOT Benchmark (`class_1.mp4` — 1906×1080 @ 30 FPS, 300 Frames, Tesla T4)

| Method | Boxes | Unique IDs ↓ | Internal Gaps ↓ | Mean Track Len (f) ↑ | Span Coverage (%) ↑ | Jitter (px) ↓ | Tracker Time (ms/f) ↓ | End-to-End FPS ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **B1:** ByteTrack (Default) | 2050 | 21 | 71 | 97.62 | 96.49% | 0.405 | **1.548** | **66.88** |
| **B2:** BoT-SORT (Default + GMC) | 2070 | 20 | 91 | 103.50 | 96.01% | **0.362** | 16.079 | 33.15 |
| **B3:** Byte-BoT Core (Default Thresh) | 2090 | 19 | 111 | 110.00 | 95.45% | 0.366 | 1.601 | 65.98 |
| **B4: Byte-BoT Baseline (Ours)** | **2217** | **18** | **32** | **123.17** | **98.93%** | 0.388 | 1.683 | 64.18 |

### Summary of Gains
- **~1.94× faster end-to-end than BoT-SORT** (`64.18 FPS` vs `33.15 FPS`), reducing tracker step latency from `16.079 ms` to `1.683 ms`.
- **54.9% fewer internal gaps than ByteTrack** (`32` vs `71`) and **64.8% fewer than BoT-SORT** (`32` vs `91`).
- **+26.2% longer mean track length** (`123.17` vs `97.62` frames) with `98.93%` span coverage and `18` unique IDs.

## 3. Comparison Video
2×2 comparison output across all four baselines: [`00_compare_4baselines_2x2.mp4`](BYTE_BOT_STATIC_BASELINE/class_1_300f_best/videos/00_compare_4baselines_2x2.mp4)
```[cite: 3, 4, 5, 6, 7]

