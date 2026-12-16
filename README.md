# Classroom Student Behavior Detection & Multi-Object Tracking (MOT)

A real-time Computer Vision pipeline for 6-class classroom student behavior detection and multi-object tracking, featuring a custom online hybrid tracker (**Byte-BoT Static**) optimized for fixed-camera classroom environments.

## 1. Detection Model (YOLO26n — 6 Classes)
- **Classes:** `Raise_hand`, `Read`, `Write`, `OnPhone`, `Bow_head`, `Sleep`
- **Training Setup:** PyTorch 2.11.0+cu130, Ultralytics 8.4.227, NVIDIA Tesla T4 GPU (163 epochs)
- **Best Validation Performance (Epoch #143):**
  - **Precision:** `0.8353` | **Recall:** `0.8145`
  - **mAP@50:** `0.8565` | **mAP@50-95:** `0.6554`

## 2. Custom Hybrid Tracker (`ByteBoTStaticTracker`)
Standard trackers face trade-offs in dense, static-camera classrooms: ByteTrack loses tracks easily during short occlusions, while BoT-SORT's Global Motion Compensation (GMC) adds heavy CPU overhead (~16 ms/frame) despite the camera being stationary.

To resolve this with **zero offline post-processing**, `ByteBoTStaticTracker` extends `BOTSORT` with:
- **Static-Camera Optimization:** Disabled redundant GMC (`gmc_method: none`) and ReID overhead while keeping BoT-SORT's XYWH Kalman filter.
- **Velocity Damping (`vel_damp = 0.50`):** Dampens velocity drift for lost tracks (`lost_stracks`) to prevent bounding boxes from drifting away during brief occlusions.
- **DIoU Cost Matrix (`diou_beta = 0.20`):** Replaces pure IoU matching with Distance-IoU to improve center-distance alignment in crowded desks.
- **Classroom Threshold Tuning:** Adjusted `track_buffer=60` and `track_low_thresh=0.05` for stable long-horizon tracking.

## 3. Benchmark Results (`class_1.mp4` — 1906x1080 @ 30 FPS, 300 Frames)

| Method | Boxes | Unique IDs ↓ | Internal Gaps ↓ | Mean Track Len (f) ↑ | Span Coverage (%) ↑ | Jitter (px) ↓ | Tracker Time (ms/f) ↓ | End-to-End FPS ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **B1:** ByteTrack (Default) | 2050 | 21 | 71 | 97.62 | 96.49% | 0.405 | **1.548** | **66.88** |
| **B2:** BoT-SORT (Default + GMC) | 2070 | 20 | 91 | 103.50 | 96.01% | **0.362** | 16.079 | 33.15 |
| **B3:** Byte-BoT Core (Default Thresh) | 2090 | 19 | 111 | 110.00 | 95.45% | 0.366 | 1.601 | 65.98 |
| **B4: Byte-BoT Baseline (Ours)** | **2217** | **18** | **32** | **123.17** | **98.93%** | 0.388 | 1.683 | 64.18 |

### Key Takeaways
- **~1.94× faster than BoT-SORT** (`64.18 FPS` vs `33.15 FPS`), cutting pure tracker latency by **~9.5×** (`1.683 ms` vs `16.079 ms`).
- **54.9% fewer internal gaps than ByteTrack** (`32` vs `71`) and **64.8% fewer than BoT-SORT** (`32` vs `91`).
- **+26.2% longer average tracks** (`123.17` vs `97.62` frames) with **98.93%** span coverage and fewer fragmented IDs (`18` vs `21`).

## 4. Visual Comparison
A 2×2 side-by-side comparison video (`B1` vs `B2` vs `B3` vs `B4`) is available in [`00_compare_4baselines_2x2.mp4`](BYTE_BOT_STATIC_BASELINE/class_1_300f_best/videos/00_compare_4baselines_2x2.mp4).