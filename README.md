# DepthDrive — Real-Time 3D Road Perception for NVIDIA Jetson

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![Framework](https://img.shields.io/badge/Framework-PyTorch-orange.svg)
![Platform](https://img.shields.io/badge/Platform-NVIDIA%20Jetson-brightgreen.svg)
![License](https://img.shields.io/github/license/nawfel-9/DepthDrive)

DepthDrive is a real-time perception system designed for NVIDIA Jetson devices. It detects road
objects, estimates their distance in meters, and calculates their speed in km/h — using only a
single camera.

![Screenshot](assets/screenshot.png)

---

## I. Features

- **Real-time Object Detection & Tracking** — YOLO11n-seg (TensorRT engine) detects, segments,
  and tracks objects (people, cars) with persistent IDs.
- **Monocular Depth Estimation** — Depth Anything V2 Small or MiDaS Small (TensorRT engine)
  generates a dense depth map from a single camera frame.
- **Metric Distance Estimation** — A dynamic calibration algorithm uses detected persons as a
  real-world "ruler" (pinhole camera model) to convert relative depth into metric distance (meters).
- **Speed Estimation** — Calculates real-time speed (km/h) per tracked object from its change in
  3D position over time.
- **Optimized for Jetson** — The entire pipeline leverages TensorRT for GPU-accelerated inference
  on NVIDIA Jetson platforms.
- **Modular & Configurable** — All parameters (camera source, model paths, thresholds, frame-skip,
  etc.) are controlled from a single `configs/main_config.yaml` file.

---

## II. Tech Stack

| Dependency | Purpose |
|---|---|
| Python 3.8+ | |
| PyTorch | Model loading, GPU tensor operations |
| TensorRT | High-performance inference on NVIDIA GPUs |
| OpenCV | Camera I/O, image processing, visualization |
| Ultralytics | YOLO11 detection/tracking + TensorRT export |
| Hugging Face `transformers` | Depth Anything V2 model loading |
| NumPy | Numerical array operations |
| PyYAML | Configuration file parsing |

---

## III. System Architecture

Each frame passes through the following sequential pipeline:

```
Camera → Detection & Tracking → Depth Estimation → Fusion & Guidance → Visualization
```

1. **Camera** — Captures a frame from a video file or live camera (`camera.py`).
2. **Detection & Tracking** — YOLO11n-seg identifies objects and assigns persistent tracking IDs
   (`detection.py`).
3. **Depth Estimation** — The depth model produces a dense inverse-depth map (`depth.py`).
4. **Fusion & Guidance** — Combines segmentation masks with the depth map to compute 3D position,
   metric distance, and speed. Dynamically recalibrates the scale factor when a person is visible
   (`guidance.py`).
5. **Visualization** — Annotates the frame with bounding boxes, tracking trails, distance, and
   speed (`visualizer.py`).

---

## IV. Project Structure

```
DepthDrive/
├── assets/                       # Screenshots / media
├── configs/
│   └── main_config.yaml          # All runtime configuration (edit before running)
├── scripts/                      # Standalone model-export utilities
│   ├── export_yolo.py            # YOLO11n-seg → TensorRT .engine
│   ├── export_depth_anything.py  # Depth Anything V2 → ONNX
│   └── export_midas.py           # MiDaS Small → ONNX
├── src/
│   ├── main.py                   # Entry point: loads config, starts DrivingAssistant
│   ├── application.py            # DrivingAssistant: main loop and component wiring
│   └── assistant/
│   │   ├── camera.py             # Camera capture (V4L2 backend with fallback)
│   │   ├── depth.py              # DepthEstimator (Depth Anything V2 + MiDaS)
│   │   ├── detection.py          # ObjectDetector wrapper around YOLO11
│   │   ├── guidance.py           # Scale calibration, distance and speed calculation
│   │   ├── intrinsics.py         # Camera intrinsics with resolution scaling
│   │   ├── trt_model.py          # Generic TensorRT engine wrapper
│   │   └── visualizer.py         # Frame annotation (trails, labels, debug HUD)
│   └── utils/
│       ├── benchmark_logger.py   # CSV-based FPS / inference-time logger
│       ├── config_loader.py      # YAML config loader
│       └── helpers.py            # Image resize and 3D reprojection utilities
├── models/                       # ⚠ Gitignored — place your .engine files here
├── data/raw/                     # ⚠ Gitignored — place your video files here
├── logs/                         # ⚠ Gitignored — benchmark CSVs written here at runtime
├── requirements.txt
├── .gitignore
└── LICENSE
```

---

## V. Installation & Setup

### 1. Prerequisites

- An NVIDIA Jetson device (JetPack 4.6+) **or** a desktop PC with an NVIDIA GPU, CUDA, and
  TensorRT installed.
- A webcam or video file for input.

### 2. Clone the Repository

```bash
git clone https://github.com/nawfel-9/DepthDrive.git
cd DepthDrive
```

### 3. Set Up the Python Environment

```bash
python3 -m venv env
source env/bin/activate   # Windows: env\Scripts\activate
```

### 4. Install PyTorch & TensorRT (platform-specific — do this first)

> **Do not** skip this step and jump straight to `pip install -r requirements.txt`. PyTorch and
> TensorRT must match your CUDA / JetPack version exactly.

- **NVIDIA Jetson**: Follow the
  [PyTorch for Jetson guide](https://forums.developer.nvidia.com/t/pytorch-for-jetson/72048)
  for your JetPack version. TensorRT is bundled with JetPack.
- **Desktop NVIDIA GPU**: Follow the
  [official PyTorch install guide](https://pytorch.org/get-started/locally/) and the
  [NVIDIA TensorRT install guide](https://docs.nvidia.com/deeplearning/tensorrt/install-guide/).

### 5. Install Remaining Dependencies

```bash
pip install -r requirements.txt
```

### 6. Create Required Directories

The `models/` and `data/raw/` directories are gitignored (they hold large binary files).
Create them manually:

```bash
mkdir -p models data/raw
```

---

## VI. Preparing the AI Models

The pipeline requires `.engine` (TensorRT) files. Follow the steps below to generate them.

### Step 1 — Export YOLO11n-seg to TensorRT

Download the base model (`yolo11n-seg.pt`) from
[Ultralytics](https://docs.ultralytics.com/models/yolo11/) and place it in `models/`. Then run:

```bash
python scripts/export_yolo.py
```

This writes `models/yolo11n-seg.engine`.

> **DLA caveat**: The script defaults to `DEVICE = "dla:0"` (Jetson DLA accelerator). Desktop GPU
> users must edit `scripts/export_yolo.py` and change `DEVICE` to `0` before running.

### Step 2 — Export the Depth Model to ONNX

**Depth Anything V2 Small** (recommended):

```bash
python scripts/export_depth_anything.py
```

Writes `models/depth_anything_v2_small.onnx`.

**MiDaS Small** (alternative):

```bash
python scripts/export_midas.py
```

Writes `models/midas_small.onnx`.

### Step 3 — Convert Depth ONNX to TensorRT Engine

The depth export scripts produce `.onnx` files. Convert them to `.engine` with `trtexec`
(included with TensorRT):

```bash
# For Depth Anything V2:
trtexec \
  --onnx=models/depth_anything_v2_small.onnx \
  --saveEngine=models/depth_anything_v2_small.engine \
  --fp16

# For MiDaS:
trtexec \
  --onnx=models/midas_small.onnx \
  --saveEngine=models/midas_small.engine \
  --fp16
```

> **Note**: These `trtexec` commands are representative. Verify the precision flags (`--fp16` vs
> `--int8`) and any DLA flags against your TensorRT version and hardware.

---

## VII. Configuration Reference

All runtime settings live in `configs/main_config.yaml`. Edit this file before running.

| Key | Default | Description |
|---|---|---|
| `camera.source` | `"data/raw/vid_test2.mp4"` | Video file path or webcam index (e.g. `0`) |
| `camera.width` | `640` | Processing width in pixels (webcam only; also used for intrinsics scaling) |
| `camera.height` | `360` | Processing height in pixels (webcam only) |
| `camera.fps` | `24` | Target camera FPS (webcam only) |
| `camera.buffer_size` | `1` | OpenCV capture buffer size (1 minimizes latency) |
| `detection_model.enabled` | `true` | Enable / disable the detection model |
| `detection_model.weights_path` | `"models/yolo11n-seg.engine"` | Path to the YOLO TensorRT engine |
| `detection_model.confidence_threshold` | `0.5` | Minimum detection confidence (0–1) |
| `detection_model.target_classes` | `[0, 2]` | COCO class IDs to detect (0=person, 2=car) |
| `detection_model.process_every_n_frames` | `1` | Run detection every N frames (increase to reduce load) |
| `depth_model.enabled` | `true` | Enable / disable the depth model |
| `depth_model.engine_path` | `"models/depth_anything_v2_small.engine"` | Path to the depth TensorRT engine |
| `guidance.scaling_factors.depth_anything` | `3000.0` | Scale constant for Depth Anything (tune until distances look right) |
| `guidance.scaling_factors.midas` | `2000.0` | Scale constant for MiDaS (tune until distances look right) |
| `performance.display_width` | `960` | Display window width in pixels |
| `performance.target_fps` | `24` | Target FPS cap (0 = uncapped) |

---

## VIII. Usage

```bash
python -m src.main
```

Press `q` in the display window to quit.

Benchmark data (per-frame FPS and depth inference latency) is automatically written to `logs/`
as CSV files.

---

## IX. Limitations & Future Work

- **Experimental Accuracy**: Distance and speed estimates are proof-of-concept. Do not rely on
  them for any real-world safety-critical application.
- **Camera Calibration**: For accurate results, calibrate your camera and update the `base_*`
  parameters in `src/assistant/intrinsics.py`. The current values (`fx=fy=975.0` at 1280×720)
  are placeholders.
- **Video-file resolution**: `camera.width` / `camera.height` are only applied when the source is
  a live webcam (`source` is an integer). For video files, the native resolution is used, but
  `CameraIntrinsics` still scales from `camera.width` — keep this value consistent with your video.
- **TensorRT API version**: `src/assistant/trt_model.py` uses the TRT 8.x binding API
  (`get_binding_shape`, `execute_async_v2`). These APIs were removed in TRT 10+. If you upgrade
  TensorRT, migrate to the new `get_tensor_name` / `execute_async_v3` API.
- **Speed estimation state**: `guidance.py` holds per-object speed state in module-level
  dictionaries. A future refactor should encapsulate this state inside `DrivingAssistant`.
- **Future Work**:
  - Sensor fusion with IMU data for more robust speed estimation.
  - Custom detection model trained on a dedicated road-scene dataset.
  - Statistical validation against LiDAR ground truth.
  - Multi-threaded pipeline for higher throughput.
  - Stereo camera support (removes the need for a depth model entirely).

---

## X. Documentation

In-depth technical docs live in [`docs/`](docs/):

| | |
|---|---|
| [Architecture](docs/architecture.md) | Component map and runtime data flow |
| [Frame Pipeline](docs/frame-pipeline.md) | Per-frame processing walkthrough |
| [Guidance Algorithm](docs/guidance-algorithm.md) | Scale calibration, distance, and speed math |
| [Models & Inference](docs/models-and-inference.md) | TrtModel, DepthEstimator, ObjectDetector internals |
| [Camera & Calibration](docs/camera-and-calibration.md) | Pinhole model, intrinsics, how to calibrate |

---

## 🤝 Contributing

Contributions, issues, and feature requests are welcome. Contact:
nawfel.elkhamkhoumi2004@gmail.com

---

## 📄 License

MIT License — see the [LICENSE](LICENSE) file for details.
