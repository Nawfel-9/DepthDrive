"""Distance and speed of tracked objects, from their masks and a relative depth map."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from src.utils.helpers import mask_to_frame

PERSON_CLASS = 0
# Assumed height of every person, used as the ruler of the scene.
PERSON_HEIGHT_METERS = 1.75
# Scales outside this range come from a bad measurement, such as a half-hidden person.
MIN_SCALE, MAX_SCALE = 50, 5000
# Share of each new measurement in the running averages. Lower is smoother.
DEPTH_SMOOTHING = 0.2
SCALE_SMOOTHING = 0.1
# Speed is measured over this time span. Between two single frames, the noise of
# the distance estimate is larger than the real movement.
SPEED_WINDOW_SECONDS = 0.5
# Shorter spans give no speed yet.
MIN_SPEED_SPAN_SECONDS = 0.2
# A movement smaller than this share of the object's distance counts as noise, and
# the speed is zero. It is measured in meters, not pixels: a car driving straight
# towards the camera hardly moves in the image.
MOVEMENT_DEADZONE = 0.03
# An object unseen for this long is forgotten.
FORGET_AFTER_SECONDS = 5.0


@dataclass
class TrackedObject:
    """What is known about one object. Distances in meters, speed in km/h."""

    id: int
    box: tuple = (0, 0, 0, 0)
    last_seen: float = 0.0
    depth: float | None = None  # Smoothed depth value, used to find the scale
    distances: deque = field(default_factory=lambda: deque(maxlen=10))
    positions: deque = field(default_factory=deque)  # (position, time) over the speed window
    speeds: deque = field(default_factory=lambda: deque(maxlen=5))
    trail: deque = field(default_factory=lambda: deque(maxlen=20))  # Centers in the image

    @property
    def center(self):
        left, top, right, bottom = self.box
        return (left + right) // 2, (top + bottom) // 2

    @property
    def distance(self):
        return float(np.mean(self.distances)) if self.distances else None

    @property
    def speed(self):
        return float(np.mean(self.speeds)) if self.speeds else None


def measure_speed(positions):
    """Speed in km/h over a series of (position, time), or None if it is too short."""
    (start, start_time), (end, end_time) = positions[0], positions[-1]
    elapsed = end_time - start_time
    if elapsed < MIN_SPEED_SPAN_SECONDS:
        return None
    moved = np.linalg.norm(np.subtract(end, start))
    return moved / elapsed * 3.6 if moved >= MOVEMENT_DEADZONE * end[2] else 0.0


class Guidance:
    """
    Turns relative depth into meters.

    distance = scale / depth value, and the scale comes from the people in view,
    whose real height is roughly known.
    """

    def __init__(self, intrinsics, initial_scale):
        self.intrinsics = intrinsics
        self.scale = initial_scale
        self.tracks = {}

    def update(self, detections, depth_map, time):
        """
        Measures the objects of one frame and returns those that have a distance.

        time is when the frame was captured, in seconds. For a video file it must be
        the position in the video, not the time spent processing it.
        """
        self.tracks = {i: t for i, t in self.tracks.items() if time - t.last_seen < FORGET_AFTER_SECONDS}
        if detections.masks is None:
            return []

        found = []
        scale = None
        for box, mask in zip(detections.boxes, detections.masks.data):
            if box.id is None:
                continue
            region = mask_to_frame(mask.cpu().numpy(), *depth_map.shape)
            # The median ignores the few wrong pixels at the border of the mask.
            depth = float(np.median(depth_map[region])) if region.any() else 0.0
            if depth <= 0:
                continue

            track = self.tracks.setdefault(int(box.id[0]), TrackedObject(int(box.id[0])))
            track.box = tuple(int(value) for value in box.xyxy[0])
            track.last_seen = time
            track.depth = depth if track.depth is None else (
                DEPTH_SMOOTHING * depth + (1 - DEPTH_SMOOTHING) * track.depth)
            found.append((track, depth))
            if scale is None and int(box.cls[0]) == PERSON_CLASS:
                scale = self.scale_from_person(region, track.depth)

        if scale is not None:
            self.scale = SCALE_SMOOTHING * scale + (1 - SCALE_SMOOTHING) * self.scale
        for track, depth in found:
            self.locate(track, self.scale / depth, time)
        return [track for track, _ in found]

    def scale_from_person(self, region, depth):
        """Scale that gives a person of known height their height in the image, or None."""
        rows = np.flatnonzero(region.any(axis=1))
        pixel_height = rows[-1] - rows[0] + 1
        scale = PERSON_HEIGHT_METERS * self.intrinsics.fy * depth / pixel_height
        return scale if MIN_SCALE < scale < MAX_SCALE else None

    def locate(self, track, distance, time):
        """Adds a distance to a track and updates its speed."""
        track.distances.append(distance)
        track.trail.append(track.center)

        positions = track.positions
        positions.append((self.intrinsics.to_3d(*track.center, track.distance), time))
        while len(positions) > 2 and positions[1][1] <= time - SPEED_WINDOW_SECONDS:
            positions.popleft()
        speed = measure_speed(positions)
        if speed is not None:
            track.speeds.append(speed)
