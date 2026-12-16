# Classroom Student Behavior Detection & Multi-Object Tracking (MOT)

An end-to-end Computer Vision pipeline for real-time classroom student behavior detection and multi-object tracking, progressing from dataset curation and detector benchmarking (**YOLO26n** vs. **RT-DETRv4-S**) to a custom online hybrid tracker (**Byte-BoT Static**) optimized for fixed-camera classrooms.

## Repository Structure
- [`01_yolo26n_5class_baseline_eda.ipynb`](01_yolo26n_5class_baseline_eda.ipynb) — Strict 5-class dataset filtering (Roboflow), YOLO26n baseline training, and bounding-box area EDA identifying small-object bottlenecks.
- [`02_rtdetrv4_scb3_6class_train.ipynb`](02_rtdetrv4_scb3_6class_train.ipynb) — 6-class SCB-Dataset3 COCO pipeline, RT-DETRv4-S two-stage training (132 epochs), and direct PyTorch source patches (`det_solver.py`, `hybrid_encoder.py`).
- [`03_yolo26n_6class_train.ipynb`](03_yolo26n_6class_train.ipynb) — COCO-to-YOLO invalid bbox repair, train/val leakage validation, and YOLO26n 6-class training.
- [`04_byte_bot_static_mot_benchmark.ipynb`](04_byte_bot_static_mot_benchmark.ipynb) — Custom `ByteBoTStaticTracker` implementation and 4-way MOT benchmark (no offline post-processing).
- [`BYTE_BOT_STATIC_BASELINE/`](BYTE_BOT_STATIC_BASELINE/) — Exported tracker YAML config, benchmark CSV/JSON summaries, and side-by-side comparison video.

---

## 1. Object Detection Benchmark

| Experiment | Model | Dataset / Classes | Params / GFLOPs | Best Epoch | mAP@50 | mAP@50:95 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **Phase 1 (EDA Baseline)** | YOLO26n | Roboflow Strict (5 classes, 4,114 imgs) | 2.38M / 5.3G | #86 / 100 | 81.48% | 54.62% |
| **Phase 2 (High-Accuracy)** | RT-DETRv4-S | SCB-Dataset3 COCO (6 classes, 5,686 imgs) | 10.18M / 24.8G | #128 / 132 | **87.90%** | **71.22%** |
| **Phase 3 (Real-Time MOT)** | YOLO26n | SCB-Dataset3 YOLO (6 classes, 5,686 imgs) | 5.22 MB weights | #143 / 163 | 85.65% | 65.54% |

### Engineering Highlights
- **Data-Centric Analysis & Repair:** Box-area EDA on the 5-class baseline revealed that >91% of `Focused` and `Distracted` boxes occupy <1% of image area. For the 6-class SCB-Dataset3 dataset (`Raise_hand`, `Read`, `Write`, `OnPhone`, `Bow_head`, `Sleep`), automated validation repaired negative-width COCO boxes, filtered 4 unrecoverable annotations, and confirmed zero train/val leakage across 4,518 train (36,040 boxes) and 1,168 val (9,534 boxes) images.
- **RT-DETRv4 Source Patching:** Fixed Stage-2 `last_epoch` counter and checkpoint saving in `det_solver.py` and resolved a CPU/GPU `pos_embed` device/dtype mismatch in `hybrid_encoder.py` to complete 2-stage AMP+EMA training via `torchrun` on Tesla T4.

---

## 2. Custom Hybrid Tracker (`ByteBoTStaticTracker`)
In fixed-camera classrooms, ByteTrack suffers from short occlusion gaps while BoT-SORT's Global Motion Compensation (GMC) adds ~16 ms/frame CPU overhead despite the camera being static. Extending Ultralytics `BOTSORT` with **zero offline post-processing**:
- **Static-Camera Optimization:** Disabled GMC (`gmc_method: none`) and ReID overhead while retaining BoT-SORT's XYWH Kalman filter.
- **Velocity Damping (`vel_damp = 0.50`):** Dampens velocity drift on `lost_stracks` during brief occlusions.
- **DIoU Matching (`diou_beta = 0.20`):** Replaces pure IoU cost with Distance-IoU for tighter desk-level center alignment.
- **Threshold Tuning:** Configured `track_buffer=60` and `track_low_thresh=0.05`.

### MOT Benchmark (`class_1.mp4` — 1906×1080 @ 30 FPS, 300 Frames, Tesla T4)

| Method | Boxes | Unique IDs ↓ | Internal Gaps ↓ | Mean Track Len (f) ↑ | Span Coverage (%) ↑ | Jitter (px) ↓ | Tracker Time (ms/f) ↓ | End-to-End FPS ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **B1:** ByteTrack (Default) | 2050 | 21 | 71 | 97.62 | 96.49% | 0.405 | **1.548** | **66.88** |
| **B2:** BoT-SORT (Default + GMC) | 2070 | 20 | 91 | 103.50 | 96.01% | **0.362** | 16.079 | 33.15 |
| **B3:** Byte-BoT Core (Default Thresh) | 2090 | 19 | 111 | 110.00 | 95.45% | 0.366 | 1.601 | 65.98 |
| **B4: Byte-BoT Baseline (Ours)** | **2217** | **18** | **32** | **123.17** | **98.93%** | 0.388 | 1.683 | 64.18 |

### Key Results
- **~1.94× faster than BoT-SORT** (`64.18 FPS` vs `33.15 FPS`), reducing tracker latency by **~9.5×** (`1.683 ms` vs `16.079 ms`).
- **54.9% fewer internal gaps than ByteTrack** (`32` vs `71`) and **64.8% fewer than BoT-SORT** (`32` vs `91`).
- **+26.2% longer average tracks** (`123.17` vs `97.62` frames) with **98.93%** span coverage and fewer fragmented IDs (`18` vs `21`).

## 3. Visual Demo
2×2 side-by-side comparison video (`B1` vs `B2` vs `B3` vs `B4`): [`00_compare_4baselines_2x2.mp4`](BYTE_BOT_STATIC_BASELINE/class_1_300f_best/videos/00_compare_4baselines_2x2.mp4)