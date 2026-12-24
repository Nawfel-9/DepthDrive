# System Architecture

> [← README](../README.md)

## Overview

DepthDrive fuses two parallel AI streams — **object detection/tracking** and **monocular depth estimation** — into a single frame-by-frame pipeline that produces metric distances (meters) and speeds (km/h) for each detected road object.

The entire system is wired together in [`src/application.py`](../src/application.py) by the `DrivingAssistant` class, which owns all components and drives the main loop.

---

## Component Map

```mermaid
graph TD
    Config["configs/main_config.yaml"]

    subgraph Startup ["Startup (once)"]
        Config -->|camera / models / guidance / performance| App
        App["DrivingAssistant\n(application.py)"]
        App -->|camera config| Cam["Camera\n(camera.py)"]
        App -->|detection config| Det["ObjectDetector\n(detection.py)"]
        App -->|depth config| Dep["DepthEstimator\n(depth.py)"]
        App -->|full config| Intr["CameraIntrinsics\n(intrinsics.py)"]
        Dep -->|engine_path| TRT["TrtModel\n(trt_model.py)"]
        Det -->|weights_path| YOLO["YOLO11n-seg\n.engine"]
        TRT -->|loads| DepEngine["Depth .engine\n(TensorRT)"]
    end

    subgraph PerFrame ["Per Frame (run loop)"]
        Cam -->|BGR frame| App
        App -->|frame| Det
        App -->|frame| Dep
        Det -->|boxes / masks / track IDs| Guid["guidance.py\nupdate_scale_factor"]
        Dep -->|depth map| Guid
        Intr -->|fx fy cx cy| Guid
        Guid -->|scale_factor S| Vis["visualizer.py\ndraw_object_details"]
        Det -->|boxes / masks| Vis
        Dep -->|depth map| Vis
        Intr -->|fx fy cx cy| Vis
        Vis -->|annotated frame| Debug["draw_debug_text\nFPS + scale HUD"]
        Debug -->|display frame| Win["cv2.imshow"]
    end

    subgraph Logging ["Logging (every frame)"]
        App -->|frame_count, fps, depth_ms| BL["BenchmarkLogger\n(benchmark_logger.py)"]
        BL -->|CSV rows| Logs[("logs/")]
    end
```

---

## Runtime Data Flow

This diagram shows what data moves between components **for a single frame**.

```mermaid
flowchart LR
    Camera -->|"BGR ndarray\n(H×W×3)"| Detector
    Camera -->|"BGR ndarray\n(H×W×3)"| DepthEst

    Detector["ObjectDetector\nYOLO11n-seg"]
    DepthEst["DepthEstimator\nDepth Anything / MiDaS"]

    Detector -->|"Results:\nboxes, masks.data,\ntrack IDs, cls"| Guidance
    DepthEst -->|"depth_map\nfloat32 [0-255]\nsame size as frame"| Guidance

    Guidance["guidance.py\nscale calibration\ndistance • speed"]
    Guidance -->|"scale_factor S\n(float)"| Visualizer

    Intrinsics["CameraIntrinsics\nfx, fy, cx, cy"] -->|scaled params| Guidance
    Intrinsics -->|scaled params| Visualizer

    Visualizer["visualizer.py"]
    Visualizer -->|"annotated frame\n+ text overlays"| Display["cv2.imshow"]
```

---

## Where State Lives

The application maintains several dictionaries that accumulate state between frames:

| Variable | Owned by | Purpose |
|---|---|---|
| `smoothed_depth_history` | `DrivingAssistant` → passed to `guidance.py` | Per-object EMA-smoothed depth value (used for scale calibration) |
| `distance_buffer` | `DrivingAssistant` → passed to `visualizer.py` | Per-object rolling buffer of recent metric distances (used for display smoothing) |
| `track_history` | `DrivingAssistant` → passed to `visualizer.py` | Per-object deque of 2D center points (used to draw the trail polyline) |
| `speed_history` | Module-level in `guidance.py` | Per-object 3D positions + timestamps of the last half second (used to compute speed) |
| `speed_buffer` | Module-level in `guidance.py` | Per-object rolling buffer of recent speed readings (used for speed smoothing) |
| `scale_factor` | `DrivingAssistant._initialize_state` | The current calibrated scale constant S (updated every frame a person is visible) |

> **Note:** `speed_history` and `speed_buffer` live at module level inside `guidance.py` rather than being threaded through as arguments. This is a known inconsistency — see [guidance-algorithm.md](guidance-algorithm.md#state-management).

---

## Module Summary

| File | Responsibility |
|---|---|
| [`src/main.py`](../src/main.py) | Entry point — loads config, creates `DrivingAssistant`, calls `run()` |
| [`src/application.py`](../src/application.py) | Main loop, component wiring, frame dispatch |
| [`src/assistant/camera.py`](../src/assistant/camera.py) | `cv2.VideoCapture` with V4L2 / fallback backend selection |
| [`src/assistant/detection.py`](../src/assistant/detection.py) | YOLO11n-seg wrapper — runs tracking, returns `Results` object |
| [`src/assistant/depth.py`](../src/assistant/depth.py) | DepthEstimator — selects preprocessing, calls TrtModel, normalizes output |
| [`src/assistant/trt_model.py`](../src/assistant/trt_model.py) | Generic TensorRT engine wrapper — memory allocation + async inference |
| [`src/assistant/guidance.py`](../src/assistant/guidance.py) | Dynamic scale calibration, depth smoothing, distance/speed calculation |
| [`src/assistant/intrinsics.py`](../src/assistant/intrinsics.py) | Camera intrinsics with resolution-aware scaling |
| [`src/assistant/visualizer.py`](../src/assistant/visualizer.py) | Per-object annotation (trail, label), debug HUD |
| [`src/utils/helpers.py`](../src/utils/helpers.py) | `resize_with_aspect_ratio`, `reproject_to_3d` |
| [`src/utils/config_loader.py`](../src/utils/config_loader.py) | YAML → dict loader |
| [`src/utils/benchmark_logger.py`](../src/utils/benchmark_logger.py) | CSV logging — per-run detailed log + cumulative summary |

---

## See Also

- [Frame Pipeline](frame-pipeline.md) — detailed per-frame flowcharts
- [Guidance Algorithm](guidance-algorithm.md) — scale calibration, distance, and speed math
- [Models & Inference](models-and-inference.md) — TrtModel, DepthEstimator, ObjectDetector internals
- [Camera & Calibration](camera-and-calibration.md) — pinhole model and intrinsics scaling
