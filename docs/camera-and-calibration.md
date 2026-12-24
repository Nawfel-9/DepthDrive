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

In DepthDrive, `CameraIntrinsics.to_3d` does this conversion, and the result is used to measure speed.

The focal length `fy` also appears directly in the **scale calibration formula** inside [`guidance.py`](../src/assistant/guidance.py):

```
S = (H_person_meters × fy × d_normalized) / pixel_height_of_person
```

Incorrect `fy` → incorrect `S` → all metric distances are wrong. Getting calibration right is the single most impactful thing you can do to improve accuracy.

---

## CameraIntrinsics and Resolution Scaling

**File:** [`src/assistant/intrinsics.py`](../src/assistant/intrinsics.py)

Camera intrinsics are measured at a specific resolution — e.g., `1280×720`. If you then process video at `640×360` (half the width), the focal length in pixels halves too, because the same physical angle now spans half as many pixels.

`CameraIntrinsics` handles this automatically. `set_frame_size()` is called with the size of each frame, so the values always match the pixels being processed:

For a frame 640 pixels wide, the ratio is 640 / 1280 = 0.5, so a focal length of 975 becomes 487.5.

Only `cx`, `cy`, `fx`, and `fy` are scaled. Distortion coefficients are not modelled here (would require `cv2.undistort`).

---

## Current Placeholder Values

The `calibration` section of [`configs/main_config.yaml`](../configs/main_config.yaml) contains **estimates, not measured values**:

```yaml
calibration:
  width: 1280     # image size the values were measured at
  height: 720
  fx: 975.0       # estimate
  fy: 975.0       # estimate
  cx: 640.0       # image center
  cy: 360.0
```

`fx = fy = 975.0` at 1280×720 corresponds to a horizontal field of view of about 67°. This is close to many webcams, but unlikely to be exact for yours.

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

### 3. Update the settings

Copy the results into the `calibration` section of `configs/main_config.yaml`, with the size of the calibration images:

```yaml
calibration:
  width: 640
  height: 360
  fx: 612.4       # K[0,0]
  fy: 611.8       # K[1,1]
  cx: 318.2       # K[0,2]
  cy: 179.5       # K[1,2]
```

The calibration size can differ from the size of the processed frames: the values are converted automatically.

---

## See Also

- [Guidance Algorithm](guidance-algorithm.md) — how `fy` is used in the person-as-ruler scale calibration formula
- [Architecture](architecture.md) — where `CameraIntrinsics` sits in the component graph and which modules receive it

---

## Video Files

`camera.width` and `camera.height` only apply to a webcam. A video file keeps its own size, and `CameraIntrinsics` follows the frames it receives.
