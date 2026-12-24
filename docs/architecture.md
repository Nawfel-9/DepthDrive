# Architecture

> [← README](../README.md)

Each frame goes through two networks, one that finds the objects and one that estimates depth. `Guidance` combines their results into distances and speeds, and the visualizer draws them.

```mermaid
flowchart LR
    Camera -->|frame| Detector["ObjectDetector<br/>YOLO11n-seg"]
    Camera -->|frame| Depth["DepthEstimator<br/>Depth Anything or MiDaS"]
    Camera -->|capture time| Guidance
    Detector -->|masks, boxes, track IDs| Guidance
    Depth -->|depth map| Guidance
    Intrinsics["CameraIntrinsics"] -->|focal length| Guidance
    Guidance -->|tracked objects| Visualizer
    Visualizer --> Screen
```

## Files

| File | Role |
|---|---|
| [`src/main.py`](../src/main.py) | loads the settings and starts the program |
| [`src/application.py`](../src/application.py) | main loop: read, process, draw, log |
| [`src/assistant/camera.py`](../src/assistant/camera.py) | webcam, stream or video file, with the capture time of each frame |
| [`src/assistant/detection.py`](../src/assistant/detection.py) | YOLO detection and tracking |
| [`src/assistant/depth.py`](../src/assistant/depth.py) | image preparation, depth network, rescaling |
| [`src/assistant/trt_model.py`](../src/assistant/trt_model.py) | runs a TensorRT engine |
| [`src/assistant/guidance.py`](../src/assistant/guidance.py) | scale, distance and speed |
| [`src/assistant/intrinsics.py`](../src/assistant/intrinsics.py) | focal length for the current image size, pixel to meters |
| [`src/assistant/visualizer.py`](../src/assistant/visualizer.py) | drawing |
| [`src/utils/helpers.py`](../src/utils/helpers.py) | image resizing, mask to frame |
| [`src/utils/benchmark_logger.py`](../src/utils/benchmark_logger.py) | speed of each frame and summary of each run, in `logs/` |

## One frame

1. `Camera.get_frame()` returns the frame and records when it was captured. For a video file, this is the position in the video.
2. Every `process_every_n_frames` frames, `process()` runs both networks and `Guidance.update()`.
3. `draw()` shows the latest measurements on the current frame, processed or not.
4. The frame rate and the time of the depth network are written to `logs/`.

With `process_every_n_frames: 2`, both networks skip every other frame. The picture stays live, and the outlines are at most one frame late.

## State

`Guidance` holds everything that lasts between frames: the scale, and one `TrackedObject` for each object in view, with its recent distances, positions and speeds. An object that has not been seen for 5 seconds is removed, so memory use stays constant.

## See also

- [Distance and speed](guidance-algorithm.md)
- [Models](models-and-inference.md)
- [Camera calibration](camera-and-calibration.md)
