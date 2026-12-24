# Guidance Algorithm

> [← README](../README.md)

This document explains the mathematics behind [`src/assistant/guidance.py`](../src/assistant/guidance.py) — the most complex part of the codebase. It covers how DepthDrive converts a depth model's relative output into real-world meters and km/h.

---

## Why Monocular Depth Is Relative

Monocular depth models like Depth Anything V2 and MiDaS are trained on large datasets and produce **relative inverse depth maps**. This means:

- A high output value means the pixel is **close** (large inverse depth → small distance).
- A low output value means the pixel is **far away**.
- The absolute scale is **unknown** — the model has no way to know if a high value means 1 m or 100 m.

After the depth model runs, `depth.py` multiplies its output by one constant factor, set on the first frame so that its peak is 255. Call this scaled value `d` for any given pixel. Then:

```
metric_distance_meters = S / d
```

where `S` is a **scale factor** that must be determined dynamically. DepthDrive estimates `S` at runtime by using a detected person as a ruler.

---

## The Dynamic Scale Factor

### Core Idea

The pinhole camera model relates a 3D point at height `H` (meters) and distance `Z` (meters) to its projected pixel height `h_px` (pixels) via the focal length `fy`:

```
h_px = fy × H / Z
```

Rearranging for `Z`:

```
Z = fy × H / h_px
```

We know `H = 1.75 m` (assumed person height), `fy` (from camera calibration), and `h_px` (measured from the segmentation mask). But `Z` is exactly what we're trying to find — and we only have `d` (relative depth), not `Z`. So we relate them through `S`:

```
Z = S / d
```

Substituting and solving for `S`:

```
S = (H_real × fy × d) / h_px
```

This is implemented in [`calculate_scale_from_person`](../src/assistant/guidance.py):

```python
scale_factor = (ASSUMED_PERSON_HEIGHT_METERS * intrinsics.fy * person_depth) / pixel_height
```

where `person_depth` is the EMA-smoothed normalized depth value under the person's mask, and `pixel_height` is the vertical extent of that mask in pixels.

### Scale Calibration Flow

```mermaid
flowchart TD
    Call(["update_scale_factor called\nevery frame where both\ndetection + depth available"]) --> MasksCheck{detection_results.masks\nnot None?}
    MasksCheck -->|No| Return1(["return current_factor unchanged"])
    MasksCheck -->|Yes| Loop["for each tracked object"]

    Loop --> MaskDepth["get_depth_from_mask\n→ median d under mask pixels"]
    MaskDepth --> EMA1["EMA smooth d\nα=0.2\nsmoothd = 0.2×d + 0.8×last_smoothd"]
    EMA1 --> Store["store in smoothed_depth_history\ndict keyed by tracker_id"]
    Store --> Loop

    Loop -->|"all objects processed"| FindPerson["calculate_scale_from_person\nscans for first box with cls==0 (person)\nthat has a valid smoothed depth"]

    FindPerson --> Found{person found?}
    Found -->|No| Return2(["return current_factor unchanged\nlast known good S persists"])
    Found -->|Yes| PixHeight["pixel_height = max_y - min_y\nof person mask pixels"]
    PixHeight --> Formula["S_raw = (1.75 × fy × d_smooth) / pixel_height"]
    Formula --> Sanity{"50 < S_raw < 5000?\n(sanity check)"}
    Sanity -->|No — unreliable| Return2
    Sanity -->|Yes| EMA2["EMA smooth scale\nα=0.1 (conservative)\nS = 0.1×S_raw + 0.9×current_factor"]
    EMA2 --> Return3(["return updated S"])
```

### Why Two EMA Passes?

| Stage | Alpha | Smoothes | Rationale |
|---|---|---|---|
| Depth EMA (`smoothed_depth_history`) | 0.2 | Per-object normalized depth `d` | Removes frame-to-frame depth flickering before `d` enters the scale formula |
| Scale EMA (`update_scale_factor`) | 0.1 | The computed `S` value | `S` is derived from a noisy measurement (pixel height of person), so very strong smoothing is applied. The scale should change slowly. |

The lower the alpha, the less reactive and the more smoothed the output.

### Sanity Check Range `50 < S < 5000`

This guards against degenerate measurements — e.g., when a person is partially occluded (very short `pixel_height`) or their depth reads near zero. Values outside this range are silently discarded and the existing `S` is kept.

---

## Distance Conversion

Once `S` is known, converting any object's depth value to meters is trivial:

```python
def convert_to_meters(relative_depth, scaling_factor):
    if relative_depth <= 0:
        return float('inf')
    return scaling_factor / relative_depth
```

`relative_depth` is the **median** depth under the object's segmentation mask (from `get_depth_from_mask`). Using the median instead of the mean makes this robust to partial occlusions and mask boundary pixels that might bleed into the background.

### Distance Smoothing (display only)

The raw converted distance jumps between frames due to detection jitter and depth model noise. `visualizer.py` maintains a **rolling mean buffer** over the last 10 frames per object:

```python
distance_deque = distance_buffer.setdefault(tracker_id, deque(maxlen=10))
distance_deque.append(raw_distance)
smoothed_distance = np.mean(distance_deque)
```

This smoothed value is what appears on screen. Note: it is **not** fed back into the scale calibration — that uses the EMA-smoothed raw depth (`smoothed_depth_history`), not this display-smoothed distance.

---

## Speed Estimation

Speed is computed from the **change in 3D position** of an object's bounding-box center over half a second.

### 3D Reprojection

First, the 2D center pixel `(u, v)` is reprojected into 3D using the pinhole camera model ([`helpers.py:reproject_to_3d`](../src/utils/helpers.py)):

```
X = (u - cx) × Z / fx
Y = (v - cy) × Z / fy
Z = smoothed_distance   (meters)
```

This gives a 3D point `(X, Y, Z)` in camera coordinates (meters), where Z is depth, X is horizontal offset, Y is vertical offset.

### Speed over a window

Speed is the straight-line distance between the current position and the one half a second earlier, divided by the real time between them (`SPEED_WINDOW_SECONDS = 0.5`).

```
speed_kph = ||pos_now - pos_before|| / (t_now - t_before) x 3.6
```

| Case | Result |
|---|---|
| Less than 0.2 s of history | no speed yet (`None`) |
| The same detection drawn again (`process_every_n_frames` > 1) | nothing new is measured |
| Movement below 3% of the object's distance (`MOVEMENT_DEADZONE`) | 0 km/h |
| Otherwise | the formula above |

**Why not pixels?** An earlier version compared two consecutive frames and set the speed to zero below 2 pixels of movement. A car driving straight towards the camera hardly moves in the image, so it was reported as parked.

**Why a window?** At 24 fps, a distance error of 20 cm between two frames would look like 17 km/h. Over half a second it adds less than 1.5 km/h.

### Speed smoothing

The displayed value is the mean of the last 5 measurements (`speed_buffer`, `deque(maxlen=5)`).

---

## State Management

`guidance.py` holds two module-level dictionaries:

```python
speed_history = {}   # tracker_id → deque of (pos_3d, timestamp) over the last half second
speed_buffer  = {}   # tracker_id → deque(maxlen=5) of speed readings
```

Unlike `smoothed_depth_history`, `distance_buffer`, and `track_history` (which are owned by `DrivingAssistant` and passed in as arguments), these two live at module scope. The practical consequence: **if you import `guidance.py` from two places in the same process, they share state**. In the current single-pipeline design this is harmless, but it is a design smell. A future refactor should encapsulate them inside a class (e.g., `GuidanceState`) and pass that class instance through in the same way `intrinsics` is passed.

---

## See Also

- [Camera & Calibration](camera-and-calibration.md) — the pinhole model, `fx`/`fy`/`cx`/`cy`, and how to calibrate your camera
- [Frame Pipeline](frame-pipeline.md) — where `update_scale_factor` and the per-object loop are called in the frame lifecycle
- [Models & Inference](models-and-inference.md) — how the depth map and detection results fed into this module are produced
