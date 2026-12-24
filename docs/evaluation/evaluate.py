"""Test the distance and speed calculation on a simulated road scene.

    python docs/evaluation/evaluate.py

Runs the project's own guidance code, without a camera or neural networks: a person
and a car are drawn as masks at known distances, and the depth map is generated from
those distances. The results show the errors of the method itself, not those of the
detection and depth models. Writes docs/src/data/results.json.
"""

import contextlib
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.assistant import guidance
from src.assistant.intrinsics import CameraIntrinsics
from src.utils.helpers import reproject_to_3d

W, H = 640, 360
K = 900.0  # Unknown to the program: depth value = K / distance
FPS = 24
CONFIG = {"camera": {"width": W, "height": H}}


class Scene:
    """Objects as (class, height in m, width in m, distance in m, sideways offset in m)."""

    def __init__(self, true_focal=1.0, offset=0.0, noise=0.0, seed=0):
        with contextlib.redirect_stdout(io.StringIO()):
            self.camera = CameraIntrinsics(CONFIG)
        self.f = self.camera.fy * true_focal
        self.offset, self.noise = offset, noise
        self.rng = np.random.default_rng(seed)

    def frame(self, objects):
        depth = np.full((H, W), K / 80 + self.offset, dtype=np.float32)
        masks, boxes = [], []
        for i, (cls, height, width, z, x) in enumerate(objects):
            h, w = self.f * height / z, self.f * width / z
            u, bottom = W / 2 + self.f * x / z, H / 2 + self.f * 1.3 / z
            jitter = self.rng.normal(size=2) * self.noise * 8
            top = int(round(np.clip(bottom - h + jitter[0], 0, H)))
            low = int(round(np.clip(bottom + jitter[1], 0, H)))
            left, right = int(round(np.clip(u - w / 2, 0, W))), int(round(np.clip(u + w / 2, 0, W)))
            mask = np.zeros((H, W), dtype=np.uint8)
            mask[top:low, left:right] = 1
            depth[mask.astype(bool)] = (K / z + self.offset) * (1 + self.rng.normal() * self.noise)
            masks.append(torch.from_numpy(mask))
            boxes.append(SimpleNamespace(cls=[cls], id=[i + 1], xyxy=[(left, top, right, low)]))
        return SimpleNamespace(boxes=boxes, masks=SimpleNamespace(data=masks)), depth


def distance(scene, objects, frames=80, start=3000.0, index=1):
    """Estimated distance of one object after each frame."""
    scale, history, out = start, {}, []
    for _ in range(frames):
        found, depth = scene.frame(objects)
        scale = guidance.update_scale_factor(scale, found, depth, history, scene.camera)
        value = guidance.get_depth_from_mask(found.masks.data[index].numpy(), depth)
        out.append(guidance.convert_to_meters(value, scale))
    return out


def person(height=1.75, z=8.0, x=-1.5):
    return (0, height, 0.5, z, x)


def car(z=20.0, x=1.5):
    return (2, 1.5, 1.8, z, x)


def speed(kmh, noise, seed=0, start=30.0):
    """A car driving towards the camera while a person keeps the scale calibrated."""
    guidance.speed_history.clear(), guidance.speed_buffer.clear()
    scene = Scene(noise=noise, seed=seed)
    scale, history, buffer, out = K, {}, [], []
    for i in range(FPS * 2):
        z = start - kmh / 3.6 * i / FPS
        found, depth = scene.frame([person(), car(z)])
        scale = guidance.update_scale_factor(scale, found, depth, history, scene.camera)
        value = guidance.get_depth_from_mask(found.masks.data[1].numpy(), depth)
        buffer = (buffer + [guidance.convert_to_meters(value, scale)])[-10:]  # as in visualizer.py
        left, top, right, low = found.boxes[1].xyxy[0]
        centre = ((left + right) // 2, (top + low) // 2)
        position = reproject_to_3d(*centre, float(np.mean(buffer)), scene.camera)
        out.append(guidance.get_smoothed_speed(2, position, i / FPS))
    return [None if v is None else round(float(v), 1) for v in out]


def main():
    r = lambda values: [round(float(v), 2) for v in values]
    final = lambda scene, objects: float(distance(scene, objects)[-1])
    results = {"calibration": r(distance(Scene(), [person(), car()]))}
    print("car at 20 m, first frames:", results["calibration"][:3], "after 1 s:", results["calibration"][23], "end:", results["calibration"][-1])
    results["none"] = round(final(Scene(), [(2, 1.5, 1.8, 8.0, -3.0), car()]), 1)
    print("no person in view:", results["none"])

    results["height"] = [[h, round(final(Scene(), [person(h), car()]), 2)] for h in (1.2, 1.55, 1.65, 1.75, 1.85, 1.95)]
    results["focal"] = [[f, round(final(Scene(true_focal=f), [person(), car()]), 2)] for f in (0.8, 0.9, 1.0, 1.1, 1.2)]
    results["offset"] = [[z, *[round(final(Scene(offset=o), [person(), car(z)]), 2) for o in (0.0, 5.0, 10.0)]] for z in (5, 8, 12, 20, 30, 40)]
    for key in ("height", "focal", "offset"):
        print(key, results[key])

    noisy = [abs(final(Scene(noise=0.05, seed=s), [person(), car()]) / 20 - 1) * 100 for s in range(100)]
    results["noise"] = round(float(np.mean(noisy)), 1)
    print("mean distance error with 5%% noise: %.1f%%" % results["noise"])

    results["speed"] = {str(v): {"clean": speed(v, 0.0), "noisy": speed(v, 0.02)} for v in (15, 30, 50)}
    for v, runs in results["speed"].items():
        print(f"{v} km/h: clean, second half {np.mean(runs['clean'][24:]):.1f}, noisy {np.mean(runs['noisy'][24:]):.1f}")
    still = [np.mean(speed(0, 0.02, seed=s)[24:]) for s in range(20)]
    results["still"] = round(float(np.mean(still)), 1)
    print("parked car, 2%% noise: %.1f km/h" % results["still"])
    target = ROOT / "docs" / "src" / "data" / "results.json"
    target.write_text(json.dumps(results, separators=(",", ":")), encoding="utf-8")
    print(f"Wrote {target.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
