import sys
import types
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# TensorRT is only needed to run the engines, not to test the geometry.
sys.modules.setdefault("src.assistant.trt_model", types.SimpleNamespace(TrtModel=object))

from src.application import DrivingAssistant
from src.assistant.camera import Camera
from src.assistant.depth import DepthEstimator, preprocess
from src.assistant.guidance import Guidance
from src.assistant.intrinsics import CameraIntrinsics
from src.utils.helpers import mask_to_frame

CALIBRATION = {"width": 1280, "height": 720, "fx": 975.0, "fy": 975.0, "cx": 640.0, "cy": 360.0}


def detections(objects):
    """What YOLO returns, for a list of (class, id, mask)."""
    boxes = []
    for cls, number, mask in objects:
        rows, columns = np.nonzero(mask)
        boxes.append(types.SimpleNamespace(cls=[cls], id=[number], xyxy=[
            (columns.min(), rows.min(), columns.max() + 1, rows.max() + 1)]))
    return types.SimpleNamespace(boxes=boxes, masks=types.SimpleNamespace(
        data=[torch.tensor(mask) for _, _, mask in objects]))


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
    intrinsics = CameraIntrinsics(CALIBRATION)
    intrinsics.set_frame_size(width, height)
    frame_mask = np.zeros((height, width), np.uint8)
    top, bottom = height // 4, height * 3 // 4
    frame_mask[top:bottom, width // 3:width // 2] = 1
    expected = 1.75 * 975 * (width / 1280) / (bottom - top)

    mask = letterbox(frame_mask)
    assert np.mean(mask_to_frame(mask, height, width) == frame_mask.astype(bool)) > 0.99
    guidance = Guidance(intrinsics, initial_scale=1000.0)
    depth = np.full((height, width), 100, np.float32)
    for i in range(100):  # the scale moves 10% closer at each frame
        person, = guidance.update(detections([(0, 1, mask)]), depth, i / 24)
    assert person.distance == pytest.approx(expected, rel=0.02)


def drive(distances, fps=24):
    """Speed of a car seen at each distance in turn, once the scale is known."""
    guidance = Guidance(CameraIntrinsics(CALIBRATION), initial_scale=1000.0)
    mask = np.zeros((720, 1280), np.uint8)
    mask[350:370, 630:650] = 1
    for i, distance in enumerate(distances):
        depth = np.full((720, 1280), 1000.0 / distance, np.float32)
        car, = guidance.update(detections([(2, 1, mask)]), depth, i / fps)
    return car.speed


def test_speed_of_a_car_driving_straight_at_the_camera():
    assert drive([30 - 30 / 3.6 * i / 24 for i in range(30)]) == pytest.approx(30.0, rel=0.01)


def test_small_distance_noise_is_not_a_speed():
    assert drive([20 + 0.2 * (-1) ** i for i in range(30)]) == 0.0


def test_no_speed_from_a_single_moment():
    assert drive([20, 19, 18]) is None


def test_lost_objects_are_forgotten():
    guidance = Guidance(CameraIntrinsics(CALIBRATION), initial_scale=1000.0)
    mask = np.ones((720, 1280), np.uint8)
    depth = np.full((720, 1280), 100, np.float32)
    for number in range(200):  # each second, a new car replaces the last one
        guidance.update(detections([(2, number, mask)]), depth, number)
    assert len(guidance.tracks) == 5


def test_object_without_depth_is_skipped():
    guidance = Guidance(CameraIntrinsics(CALIBRATION), initial_scale=1000.0)
    mask = np.ones((720, 1280), np.uint8)
    assert guidance.update(detections([(2, 1, mask)]), np.zeros((720, 1280), np.float32), 0.0) == []


def write_video(path, frames, size=(64, 48)):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25, size)
    for value in range(frames):
        writer.write(np.full((size[1], size[0], 3), value * 20, np.uint8))
    writer.release()


def test_camera_times_a_video_by_its_frame_rate(tmp_path):
    write_video(tmp_path / "clip.avi", 5)
    camera = Camera({"source": str(tmp_path / "clip.avi")})
    times = []
    while camera.get_frame()[0]:
        times.append(camera.frame_time)
    camera.release()
    assert times == pytest.approx([0, 0.04, 0.08, 0.12, 0.16])


class FakeEngine:
    """Stands in for TensorRT: returns the red channel of its input."""

    input_shape = (1, 3, 28, 56)

    def __init__(self, path=None):
        pass

    def __call__(self, x):
        assert tuple(x.shape) == self.input_shape
        return x[:, 0] + 3


def test_depth_scale_does_not_change_between_frames():
    estimator = DepthEstimator.__new__(DepthEstimator)
    estimator.peak = None
    assert estimator.rescale(np.zeros((2, 2))).max() == 0
    first = estimator.rescale(np.array([[1.0, 4.0]]))
    second = estimator.rescale(np.array([[1.0, 8.0]]))  # something closer appears
    assert first.max() == pytest.approx(255)
    assert second[0, 0] == pytest.approx(first[0, 0])


def test_model_input_is_normalized_rgb():
    blue = np.zeros((10, 10, 3), np.uint8)
    blue[..., 0] = 255  # OpenCV frames are BGR
    tensor = preprocess(blue, 28, 56)
    assert tensor.shape == (1, 3, 28, 56)
    assert tensor[0, :, 0, 0].numpy() == pytest.approx(
        [-0.485 / 0.229, -0.456 / 0.224, (1 - 0.406) / 0.225], rel=1e-4)


def test_whole_program_on_a_video(tmp_path, monkeypatch):
    """Everything except the two trained networks: read, measure, draw, log, close."""
    from ultralytics.engine.results import Results

    class FakeDetector:
        def __init__(self, config):
            self.calls = 0

        def track(self, frame):
            self.calls += 1
            mask = torch.zeros(1, 480, 640)
            mask[:, 100:400, 200:300] = 1
            box = torch.tensor([[200.0, 100, 300, 400, 1, 0.9, 0]])  # corners, id, confidence, class
            return Results(frame, path="", names={0: "person"}, boxes=box, masks=mask)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("src.application.ObjectDetector", FakeDetector)
    monkeypatch.setattr("src.assistant.depth.TrtModel", FakeEngine)
    shown = []
    monkeypatch.setattr(cv2, "imshow", lambda title, image: shown.append(image))
    monkeypatch.setattr(cv2, "waitKey", lambda delay: 255)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)
    write_video("clip.avi", 6, size=(640, 480))

    config = yaml.safe_load((ROOT / "configs" / "main_config.yaml").read_text(encoding="utf-8"))
    config["camera"]["source"] = "clip.avi"
    config["detection_model"]["process_every_n_frames"] = 2
    config["performance"]["target_fps"] = 0
    app = DrivingAssistant(config)
    app.run()

    assert len(shown) == 6 and shown[0].shape == (720, 960, 3)
    assert app.detector.calls == 3
    # Frames that are not processed must still show the live picture, not the last processed one.
    corner = [int(image[-1, -1].mean()) for image in shown]
    assert corner == sorted(corner) and corner[5] > corner[4]
    assert app.objects[0].distance > 0
    assert "depth_anything_v2_small" in (tmp_path / "logs" / "benchmark_summary.csv").read_text()
