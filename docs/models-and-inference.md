# Models and Inference

> [← README](../README.md)

This document explains the three AI models used by DepthDrive and the TensorRT wrapper that runs two of them.

---

## TrtModel — The TensorRT Wrapper

**File:** [`src/assistant/trt_model.py`](../src/assistant/trt_model.py)

`TrtModel` is a thin wrapper around a serialized TensorRT `.engine` file. It handles memory allocation once at startup and then runs inference as fast as possible per call.

### How TensorRT Bindings Work

A TensorRT engine has **bindings** — named buffers for each input and output tensor. At construction time, `TrtModel` allocates a GPU (`device_mem`) and host (`host_mem`) buffer for each binding. The bindings list stores the device buffer pointers, which is what TensorRT's execution context needs.

```mermaid
sequenceDiagram
    participant Caller as Caller (DepthEstimator)
    participant TRT as TrtModel
    participant GPU as CUDA GPU

    Note over TRT: __init__:<br/>deserialize engine from .engine file<br/>create execution context<br/>for each binding: allocate device_mem + host_mem

    Caller->>TRT: __call__(preprocessed_tensor)
    TRT->>GPU: inputs[0]['device'].copy_(x.flatten())
    Note over GPU: input tensor in GPU memory
    TRT->>GPU: context.execute_async_v2(bindings, stream)
    Note over GPU: TensorRT inference kernel runs asynchronously
    TRT->>GPU: stream.synchronize()
    Note over GPU: wait until kernel completes
    GPU-->>TRT: outputs[0]['device'] contains result
    TRT-->>Caller: outputs[0]['device'].cpu().numpy()
```

### API Compatibility Note

`TrtModel` uses the TensorRT 8.x binding API:

| Method used | TRT 8.x status | TRT 10+ status |
|---|---|---|
| `engine.get_binding_shape(binding)` | Supported | **Removed** |
| `engine.binding_is_input(binding)` | Supported | **Removed** |
| `context.execute_async_v2(...)` | Supported | **Removed** |

If you upgrade to TensorRT 10+, migrate to the new API: `engine.get_tensor_name()`, `context.set_tensor_address()`, and `context.execute_async_v3()`.

---

## DepthEstimator

**File:** [`src/assistant/depth.py`](../src/assistant/depth.py)

`DepthEstimator` supports two depth models. The active model is selected automatically by inspecting the engine filename — no additional config flag is needed.

### Model Selection

```mermaid
flowchart TD
    Init(["DepthEstimator.__init__(config)"]) --> Load["TrtModel(engine_path)\ndeserialize + allocate buffers"]
    Load --> Check{"engine_path contains?"}
    Check -->|"'depth_anything'"| DA["model_type = 'depth_anything'\nprocessor = AutoImageProcessor\n.from_pretrained(\n'depth-anything/Depth-Anything-V2-Small-hf'\n)"]
    Check -->|"'midas'"| MI["model_type = 'midas'\nprocessor = midas_preprocess\n(local function)"]
    Check -->|neither| Err(["ValueError — unsupported model"])
    DA --> Ready(["ready"])
    MI --> Ready
```

### Preprocessing Differences

The two models expect very different inputs:

| | Depth Anything V2 | MiDaS Small |
|---|---|---|
| Input size | Variable (model-determined, ~280×518) | Fixed 256×256 |
| Preprocessing | BGR→RGB, then HuggingFace `AutoImageProcessor` (handles resize, normalize, HWC→CHW) | Manual: BGR→RGB, resize 256×256, divide by 255, normalize with ImageNet mean/std, transpose HWC→CHW, add batch dim |
| Processor | `self.processor(images=rgb_frame, return_tensors="pt")` | `midas_preprocess(frame)` |

### Depth Estimation Flow

```mermaid
flowchart TD
    Call(["estimate_depth(frame)"]) --> TypeCheck{model_type?}
    TypeCheck -->|depth_anything| DAPrep["BGR→RGB\nprocessor(images=rgb_frame, return_tensors='pt')\n.to('cuda')\nextract ['pixel_values']"]
    TypeCheck -->|midas| MIPrep["midas_preprocess(frame)\n.to('cuda')"]

    DAPrep --> Infer["TrtModel.__call__(input)\n→ raw_output as NumPy array"]
    MIPrep --> Infer

    Infer --> Reshape["torch.from_numpy(raw_output)\n.reshape(output_shape)"]
    Reshape --> Dims{"output dims?"}
    Dims -->|2D H×W| U1["unsqueeze(0).unsqueeze(0)\n→ 1×1×H×W"]
    Dims -->|3D| U2["unsqueeze(1)\n→ 1×1×H×W"]
    Dims -->|4D| Pass["pass through"]

    U1 --> Interp["F.interpolate bicubic\n→ (original_height, original_width)"]
    U2 --> Interp
    Pass --> Interp

    Interp --> Squeeze[".squeeze().cpu().numpy()\n→ 2D float array"]
    Squeeze --> Norm["_scale_depth\n× 255 / peak of first frame"]
    Norm --> Out(["return (depth_map, inference_ms)"])
```

### Why One Fixed Scale?

Both models output **inverse depth** (closer = larger value), but their raw value ranges differ. The first usable frame sets a reference: its largest value maps to 255. The same factor is then used for the whole run, so later values can exceed 255.

Stretching every frame to its own min and max would change what a depth value means each time the scene changes, and the scale factor `S` learned on earlier frames would no longer apply.

The models only predict depth up to an unknown scale and offset, which can still drift between frames. Distances are therefore estimates, most reliable while a fully visible person is in view.

The distance formula becomes: `distance_meters = S / scaled_depth_value`

---

## ObjectDetector

**File:** [`src/assistant/detection.py`](../src/assistant/detection.py)

`ObjectDetector` is a thin wrapper around Ultralytics YOLO. It uses the `.track()` method rather than `.predict()`, which enables **ByteTracker** (the default Ultralytics tracker) to maintain persistent object IDs across frames.

```python
results = self.model.track(
    frame,
    classes=target_classes,   # filter to [0=person, 2=car]
    conf=self.conf,            # confidence threshold from config
    persist=True,              # keep tracker state between calls
    verbose=False,
)
return results[0]
```

`persist=True` is critical — without it, ByteTracker resets its state every call and cannot assign stable IDs.

### What `results[0]` Contains

The returned `Results` object (Ultralytics) exposes:

| Attribute | Type | Content |
|---|---|---|
| `results.boxes` | `Boxes` | Bounding boxes — iterate for `.xyxy`, `.cls`, `.conf`, `.id` per detection |
| `results.boxes[i].id` | `Tensor or None` | Tracker ID — `None` if the object has no assigned ID yet (first frame or lost track) |
| `results.boxes[i].cls` | `Tensor` | Class ID — `0` = person, `2` = car (COCO) |
| `results.masks` | `Masks or None` | Segmentation masks — `None` if no detections or model is detection-only |
| `results.masks.data[i]` | `Tensor (H×W)` | Binary mask for the i-th detection, on the model's internal output resolution |
| `results.plot(...)` | `ndarray` | Returns an annotated copy of the input frame with YOLO's own rendering |

### The `target_classes` Filter

`[0, 2]` is passed to the YOLO model, which applies the filter before the tracker sees anything. Objects of other classes (trucks, motorcycles, etc.) are not tracked and do not appear in results. To expand coverage, add more [COCO class IDs](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/coco.yaml) to `target_classes` in the config.

### The `process_every_n_frames` Pattern

Detection is the most expensive part of the pipeline. `application.py` conditionally skips it:

```python
if self.detector and (self.frame_count % detection_conf.get('process_every_n_frames', 1) == 0):
    self.last_detection_results = self.detector.track_objects(frame, ...)
```

With `N=2`, detection runs on frames 0, 2, 4, … and frames 1, 3, 5, … reuse the last result. The depth model **always runs every frame**, so depth accuracy is unaffected. The trade-off is that tracked bounding boxes are up to N-1 frames stale. For low-speed scenes this is acceptable; for fast-moving objects it causes visible lag.

---

## See Also

- [Guidance Algorithm](guidance-algorithm.md) — how the depth map and detection results are fused into metric distances and speeds
- [Frame Pipeline](frame-pipeline.md) — where and when each model is called within the main loop
- [Camera & Calibration](camera-and-calibration.md) — the camera intrinsics that the depth output feeds into
