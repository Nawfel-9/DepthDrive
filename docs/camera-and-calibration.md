# Camera & Calibration

> [← README](../README.md)

This document explains the pinhole camera model, how `CameraIntrinsics` scales to different resolutions, and what you need to do to calibrate for your own hardware.

---

## The Pinhole Camera Model

A **pinhole camera** maps a 3D world point `(X, Y, Z)` in camera coordinates to a 2D image pixel `(u, v)` using four scalar parameters called the **camera intrinsics**:

| Parameter | Symbol | Meaning |
|---|---|---|
| Focal length X | `fx` | Pixels per meter in the horizontal direction |
| Focal length Y | `fy` | Pixels per meter in the vertical direction |
| Principal point X | `cx` | Horizontal pixel coordinate of the optical axis centre |
| Principal point Y | `cy` | Vertical pixel coordinate of the optical axis centre |

The projection formulas are:

```
u = fx × (X / Z) + cx
v = fy × (Y / Z) + cy
```

And the inverse — **reprojection** from 2D pixel + depth back to 3D:

```
X = (u - cx) × Z / fx
Y = (v - cy) × Z / fy
Z = Z (depth, meters)
```

```mermaid
flowchart LR
    subgraph World ["3D World (camera coords)"]
        P["Point (X, Y, Z)\nin meters"]
    end

    subgraph Image ["2D Image Plane"]
        UV["Pixel (u, v)\nin pixels"]
    end

    P -->|"u = fx·X/Z + cx\nv = fy·Y/Z + cy"| UV
    UV -->|"X = (u−cx)·Z/fx\nY = (v−cy)·Z/fy\nZ = depth"| P
```

In DepthDrive, reprojection is done by [`reproject_to_3d`](../src/utils/helpers.py) (called from [`visualizer.py`](../src/assistant/visualizer.py)) and the result feeds into the speed estimator.

The focal length `fy` also appears directly in the **scale calibration formula** inside [`guidance.py`](../src/assistant/guidance.py):

```
S = (H_person_meters × fy × d_normalized) / pixel_height_of_person
```

Incorrect `fy` → incorrect `S` → all metric distances are wrong. Getting calibration right is the single most impactful thing you can do to improve accuracy.

---

## CameraIntrinsics and Resolution Scaling

**File:** [`src/assistant/intrinsics.py`](../src/assistant/intrinsics.py)

Camera intrinsics are measured at a specific resolution — e.g., `1280×720`. If you then process video at `640×360` (half the width), the focal length in pixels halves too, because the same physical angle now spans half as many pixels.

`CameraIntrinsics` handles this automatically:

```mermaid
flowchart TD
    Config["config['camera']['width']\ne.g. 640"] --> Scale["scale = processing_width / calibration_width\n= 640 / 1280 = 0.5"]
    Base["Base intrinsics (at calibration res)\nfx=975.0, fy=975.0\ncx=640.0, cy=360.0"] --> Scale
    Scale --> Scaled["Scaled intrinsics (at processing res)\nfx = 975.0 × 0.5 = 487.5\nfy = 975.0 × 0.5 = 487.5\ncx = 640.0 × 0.5 = 320.0\ncy = 360.0 × 0.5 = 180.0"]
    Scaled --> Use["Used by guidance.py\nand visualizer.py"]
```

Only `cx`, `cy`, `fx`, and `fy` are scaled. Distortion coefficients are not modelled here (would require `cv2.undistort`).

---

## Current Placeholder Values

The values hardcoded in [`intrinsics.py`](../src/assistant/intrinsics.py) are **estimates, not measured values**:

```python
self.calibration_width  = 1280
self.calibration_height = 720
self.base_fx = 975.0    # placeholder
self.base_fy = 975.0    # placeholder
self.base_cx = 640.0    # = width / 2  (assumes centered principal point)
self.base_cy = 360.0    # = height / 2
```

`fx = fy = 975.0` at 1280×720 corresponds roughly to a ~74° horizontal FOV camera — a reasonable estimate for many webcams, but unlikely to be exact for your specific hardware.

**If these values are wrong, all metric distances will be proportionally wrong.** The dynamic scale factor partially compensates when a person is visible, but the compensation is only as accurate as `fy`.

---

## How to Calibrate Your Camera

Accurate calibration requires a printed checkerboard and OpenCV's calibration pipeline. This is a one-time offline process.

### 1. Collect images

Print and attach a checkerboard (e.g., 9×6 inner corners) to a flat surface. Capture 20–30 frames from different angles and distances with your actual camera at your target resolution (`640×360` or whatever `camera.width × camera.height` is set to in the config).

### 2. Run calibration

```python
import cv2
import numpy as np
import glob

# Configure these to match your checkerboard
CHECKERBOARD = (9, 6)   # (cols-1, rows-1) of inner corners
SQUARE_SIZE  = 0.025    # side length of one square in meters

objp = np.zeros((CHECKERBOARD[0] * CHECKERBOARD[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:CHECKERBOARD[0], 0:CHECKERBOARD[1]].T.reshape(-1, 2)
objp *= SQUARE_SIZE

obj_points, img_points = [], []

for fname in glob.glob("calibration_images/*.jpg"):
    img = cv2.imread(fname)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ret, corners = cv2.findChessboardCorners(gray, CHECKERBOARD)
    if ret:
        obj_points.append(objp)
        img_points.append(corners)

ret, K, dist, rvecs, tvecs = cv2.calibrateCamera(
    obj_points, img_points, gray.shape[::-1], None, None
)

print(f"fx={K[0,0]:.2f}  fy={K[1,1]:.2f}  cx={K[0,2]:.2f}  cy={K[1,2]:.2f}")
print(f"Reprojection error: {ret:.4f} px")  # < 0.5 px is good
```

### 3. Update intrinsics.py

Replace the placeholder values in [`src/assistant/intrinsics.py`](../src/assistant/intrinsics.py):

```python
# Set these to your actual calibration results at your calibration resolution
self.calibration_width  = 640   # the width you calibrated at
self.calibration_height = 360
self.base_fx = 612.4            # from K[0,0]
self.base_fy = 611.8            # from K[1,1]
self.base_cx = 318.2            # from K[0,2]
self.base_cy = 179.5            # from K[1,2]
```

If you calibrate at the same resolution you process at, `scale = 1.0` and the values are used as-is. If you calibrate at a higher resolution (e.g., 1280×720) and process at a lower one (e.g., 640×360), set `calibration_width/height` to the calibration resolution and `camera.width/height` in the config to the processing resolution — the scaling factor handles the rest.

---

## See Also

- [Guidance Algorithm](guidance-algorithm.md) — how `fy` is used in the person-as-ruler scale calibration formula
- [Architecture](architecture.md) — where `CameraIntrinsics` sits in the component graph and which modules receive it

---

## The Video-File Resolution Caveat

When `camera.source` is a **video file** (a string path), the `camera.width` and `camera.height` settings from the config are **not applied** to the capture:

```python
# camera.py — settings only applied for live webcam (int source)
if isinstance(self.source, int):
    self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, config['width'])
    self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config['height'])
```

The video plays at its native resolution. However, `CameraIntrinsics` always scales using `config['camera']['width']`. This means you should set `camera.width` in the config to match the **actual pixel width of your video file**, not an arbitrary target resolution, so that the intrinsics scale to the right value.
