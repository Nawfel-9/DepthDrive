import sys
import types
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
# TensorRT is only needed to run the engines, not to test the geometry.
sys.modules.setdefault("src.assistant.trt_model", types.SimpleNamespace(TrtModel=object))

from src.assistant import guidance
from src.assistant.camera import Camera
from src.assistant.depth import DepthEstimator, midas_preprocess
from src.assistant.intrinsics import CameraIntrinsics
from src.utils.helpers import mask_to_frame


def letterbox(frame_mask, size=640):
    height, width = frame_mask.shape
    gain = min(size / height, size / width)
    new_w, new_h = round(width * gain), round(height * gain)
    out = np.zeros((size, size), np.uint8)
    top, left = round((size - new_h) / 2 - 0.1), round((size - new_w) / 2 - 0.1)
    out[top:top + new_h, left:left + new_w] = cv2.resize(frame_mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
    return out


@pytest.mark.parametrize("width, height", [(640, 360), (1280, 720), (1920, 1080), (720, 1280)])
def test_person_distance(width, height):
    intrinsics = CameraIntrinsics({"camera": {"width": 640, "height": 360}})
    intrinsics.set_frame_size(width, height)
    frame_mask = np.zeros((height, width), np.uint8)
    top, bottom = height // 4, height * 3 // 4
    frame_mask[top:bottom, width // 3:width // 2] = 1
    expected = 1.75 * 975 * (width / 1280) / (bottom - top)

    mask = letterbox(frame_mask)
    depth = np.full((height, width), 100, np.float32)
    results = types.SimpleNamespace(
        masks=types.SimpleNamespace(data=[torch.tensor(mask)]),
        boxes=[types.SimpleNamespace(cls=[0], id=[1])],
    )
    scale = guidance.calculate_scale_from_person(results, depth, {1: 100.0}, intrinsics)
    assert guidance.convert_to_meters(100.0, scale) == pytest.approx(expected, rel=0.02)
    assert np.mean(mask_to_frame(mask, height, width) == frame_mask.astype(bool)) > 0.99


def test_speed_uses_capture_time_and_ignores_repeated_detections():
    guidance.speed_history.clear()
    guidance.speed_buffer.clear()
    for i in range(10):  # 0.5 m per frame at 20 fps = 10 m/s = 36 km/h
        for _ in range(3):  # the same detection drawn on three frames
            speed = guidance.get_smoothed_speed(1, (i * 0.5, 0, 10), i / 20)
    assert speed == pytest.approx(36.0)


def test_speed_of_a_car_driving_straight_at_the_camera():
    guidance.speed_history.clear()
    guidance.speed_buffer.clear()
    for i in range(30):  # 30 km/h at 24 fps, seen from 30 m
        speed = guidance.get_smoothed_speed(1, (0, 0, 30 - 30 / 3.6 * i / 24), i / 24)
    assert speed == pytest.approx(30.0)


def test_small_distance_noise_is_not_a_speed():
    guidance.speed_history.clear()
    guidance.speed_buffer.clear()
    for i in range(30):
        speed = guidance.get_smoothed_speed(1, (0, 0, 20 + 0.2 * (-1) ** i), i / 24)
    assert speed == 0.0


def test_camera_times_a_video_by_its_frame_rate(tmp_path):
    path = str(tmp_path / "clip.avi")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 25, (64, 48))
    for _ in range(5):
        writer.write(np.zeros((48, 64, 3), np.uint8))
    writer.release()
    camera = Camera({"source": path, "width": 640, "height": 360})
    times = []
    while camera.get_frame()[0]:
        times.append(camera.frame_time)
    camera.cap.release()
    assert times == pytest.approx([0, 0.04, 0.08, 0.12, 0.16])


def test_depth_scale_does_not_change_between_frames():
    estimator = DepthEstimator.__new__(DepthEstimator)
    estimator.depth_reference = None
    assert estimator._scale_depth(np.zeros((2, 2))).max() == 0
    first = estimator._scale_depth(np.array([[1.0, 4.0]]))
    second = estimator._scale_depth(np.array([[1.0, 8.0]]))  # something closer appears
    assert first.max() == pytest.approx(255)
    assert second[0, 0] == pytest.approx(first[0, 0])


def test_midas_input_is_normalized_rgb():
    blue = np.zeros((10, 10, 3), np.uint8)
    blue[..., 0] = 255  # OpenCV frames are BGR
    tensor = midas_preprocess(blue)[0, :, 0, 0].numpy()
    assert tensor == pytest.approx([-0.485 / 0.229, -0.456 / 0.224, (1 - 0.406) / 0.225], rel=1e-4)
