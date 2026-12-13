# Dense-Scene Object Detection Benchmark: Comparing YOLO Generations (`v3u` → `v26n`)

A reproducible computer vision experiment evaluating five generations of Ultralytics YOLO models (**YOLOv3u**, **YOLOv5nu**, **YOLOv8n**, **YOLOv10n**, and **YOLO26n**) on a dense, cluttered flea-market scene packed with overlapping people, produce, crates, and small objects.

Rather than relying solely on default inference settings (`conf=0.25`, `imgsz=640`), this benchmark tests how **confidence score calibration**, **input resolution**, and **inference latency** affect real-world detection quality in crowded scenes.

---

## Key Findings

1. **Fixed confidence thresholds (`conf=0.25`) hide architectural calibration differences:**
   At `conf=0.25` and `imgsz=640`, **YOLO26n** appeared to miss the foreground `bowl` and `potted plant` that **YOLOv8n** detected (`0.27` and `0.38`)[cite: 2, 3]. Lowering the threshold to `conf=0.05` revealed that YOLO26n *did* detect both objects (`bowl` at `0.12`, `potted plant` at `0.06`), along with dozens of `apple` and `orange` candidates—its confidence distribution simply sits lower than YOLOv8n's[cite: 7, 8].
2. **Input resolution (`640` vs. `1280`) is a major lever for small-object recall:**
   Bumping `imgsz` from `640` to `1280` (at `conf=0.25`) substantially increased true detections across small items (`bottle`, `bowl`, `cup`, `apple`, `orange`, `potted plant`) and reduced false positives such as YOLO26n misclassifying a hanging umbrella as a `person` and YOLOv8n misclassifying a straw hat as a `banana`[cite: 2, 3, 9].
3. **Accuracy vs. Latency Trade-off:**
   On the tested CPU/Colab runtime, quadrupling pixel area (`640` → `1280`) increased total per-image runtime by roughly **4×–5×** (~140–175 ms to ~700–715 ms), yielding about **1 extra detection per ~19.9 ms** for YOLOv8n and **1 extra detection per ~29.1 ms** for YOLO26n[cite: 9].

---

## Benchmark Results

*Note: Timings below reflect single-image runs on a Google Colab CPU runtime after a warm-up pass and will vary across hardware.*

### 1. Cross-Generation Comparison (`imgsz=640`, `conf=0.25`)

| Model | Checkpoints | Detections | Total Time (ms) | Notes |
| :--- | :--- | :---: | :---: | :--- |
| **YOLOv3u** | `yolov3u.pt` | 48 | 4708.4 | Heavy legacy baseline (~30×–40× slower); dense overlapping boxes |
| **YOLOv5nu** | `yolov5nu.pt` | 18 | 148.0 | Conservative predictions; focuses on high-confidence subjects |
| **YOLOv8n** | `yolov8n.pt` | 22 | 134.0 | Higher foreground recall at default `0.25`, with occasional false positives |
| **YOLOv10n** | `yolov10n.pt` | 17 | 115.7 | NMS-free architecture; clean, conservative detections |
| **YOLO26n** | `yolo26n.pt` | 21 | 108.5 | NMS-free architecture; fastest runtime at `640px` with tighter box geometry[cite: 5] |

### 2. Resolution & Latency Scaling (`YOLOv8n` vs. `YOLO26n`, `conf=0.25`)

| Model | `imgsz=640` Dets | `imgsz=640` Time | `imgsz=1280` Dets | `imgsz=1280` Time | Gain per Extra Latency |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **YOLOv8n** | 22 | 137.7 ms | **51** (+29) | 715.4 ms (+577.7 ms) | ~1 detection / 19.9 ms |
| **YOLO26n** | 21 | 173.3 ms | **39** (+18) | 696.6 ms (+523.3 ms) | ~1 detection / 29.1 ms[cite: 9] |

---

## Getting Started

### Installation

```bash
git clone [https://github.com/](https://github.com/)<your-username>/yolo-dense-scene-benchmark.git
cd yolo-dense-scene-benchmark
pip install ultralytics opencv-python matplotlib numpy
```

### Run the Experiments

1. **Compare all 5 YOLO generations (`imgsz=640` & `1280`):**
   ```bash
   python src/compare_versions.py
   ```
2. **Run the confidence calibration (`conf=0.05`) and resolution-vs.-latency benchmark:**
   ```bash
   python src/calibration_and_scale.py
   ```

---

## Methodology & Takeaways for Practitioners

* **Match operating points before comparing models:** Different architectures (especially NMS-free one-to-one heads vs. traditional NMS heads) calibrate raw confidence scores differently. Tune confidence thresholds to an equal false-positive rate per image rather than assuming `conf=0.25` represents the same operating point across models.
* **Warm up before timing:** Run a warm-up forward pass before recording `result.speed` (`preprocess + inference + postprocess`) so cold-start initialization does not skew millisecond benchmarks.
* **Choose resolution based on deployment constraints:** `imgsz=640` keeps nano models around ~110–175 ms on CPU for fast pipelines, whereas `imgsz=1280` (or tiled inference via SAHI) is typically better suited when small-object recall matters more than sub-200 ms CPU latency[cite: 5, 9].

---

## License

MIT License
