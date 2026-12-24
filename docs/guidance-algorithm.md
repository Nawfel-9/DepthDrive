# Distance and speed

> [← README](../README.md)

How [`src/assistant/guidance.py`](../src/assistant/guidance.py) turns relative depth into meters and km/h.

## Relative depth

Depth Anything V2 and MiDaS give each pixel a value without a unit: a higher value means closer. For a depth value `d`, the distance is

```
Z = S / d
```

where the scale `S` is unknown. It is found while the program runs, with people as the ruler.

## Finding the scale

With the focal length `fy`, a person of height `H` at distance `Z` is `h` pixels tall:

```
h = fy × H / Z
```

Replacing `Z` by `S / d` gives the scale:

```
S = H × fy × d / h
```

`Guidance.scale_from_person` applies this formula with `H = 1.75 m`. `d` is the median depth over the person's mask, and `h` is the height of the mask.

| Protection | Value | Reason |
|---|---|---|
| Average of the person's depth (`DEPTH_SMOOTHING`) | 20% new, 80% old | the depth value flickers from frame to frame |
| Average of the scale (`SCALE_SMOOTHING`) | 10% new, 90% old | the scale of a scene changes slowly, one measurement is noisy |
| Accepted range (`MIN_SCALE`, `MAX_SCALE`) | 50 to 5,000 | a half-hidden person gives an absurd scale |

Only the first person with an accepted scale is used in each frame. When nobody is visible, the last scale is kept. Before the first person, it is `depth_model.initial_scale`.

## Distance

The distance of an object is `S / d`, where `d` is the median depth over its mask. The median ignores the few wrong pixels at the border. The displayed value is the mean of the last 10 distances.

An object whose mask is empty or whose depth is zero is skipped for that frame.

## Speed

`CameraIntrinsics.to_3d` converts the center of the box and the distance into a position in meters:

```
X = (u - cx) × Z / fx
Y = (v - cy) × Z / fy
```

The speed is the length of the movement over the last half second, divided by the time between the two positions.

| Case | Result |
|---|---|
| Less than 0.2 s of history | no speed yet |
| Movement below 3% of the distance (`MOVEMENT_DEADZONE`) | 0 km/h |
| Otherwise | distance moved / time × 3.6 |

The displayed value is the mean of the last 5 measurements.

**Why meters and not pixels?** A car driving straight towards the camera hardly moves in the image. A limit in pixels would report it as parked.

**Why half a second?** At 24 fps, an error of 20 cm between two frames would look like 17 km/h. Over half a second it adds less than 1.5 km/h.

## See also

- [Architecture](architecture.md)
- [Camera calibration](camera-and-calibration.md)
