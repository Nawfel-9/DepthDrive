# Documentation Index

| Document | What it covers |
|---|---|
| [architecture.md](architecture.md) | Component map, runtime data flow diagram, where state lives |
| [frame-pipeline.md](frame-pipeline.md) | Per-frame processing walkthrough with flowcharts — the main loop, detection/depth dispatch, per-object annotation loop |
| [guidance-algorithm.md](guidance-algorithm.md) | The core math — why monocular depth is relative, the person-as-ruler scale calibration, distance conversion, speed estimation with pixel deadzone, EMA smoothing |
| [models-and-inference.md](models-and-inference.md) | TrtModel (TensorRT binding API), DepthEstimator (model selection, preprocessing, output normalisation), ObjectDetector (YOLO11 + ByteTracker) |
| [camera-and-calibration.md](camera-and-calibration.md) | Pinhole camera model, intrinsics resolution scaling, how to calibrate your own camera with OpenCV |
