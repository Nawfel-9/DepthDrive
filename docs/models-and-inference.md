# Models

> [← README](../README.md)

## Detection

[`ObjectDetector`](../src/assistant/detection.py) runs YOLO11n-seg with `.track()`, which also gives each object a number (ByteTrack). `persist=True` keeps the tracker's memory between calls. Without it, the numbers would change at every frame.

The classes are set by `detection_model.target_classes`, in [COCO numbering](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/coco.yaml).

YOLO shrinks the frame to fit its input and adds padding. [`mask_to_frame`](../src/utils/helpers.py) removes this padding, otherwise the masks would be squashed and shifted.

## Depth

[`DepthEstimator`](../src/assistant/depth.py) works with Depth Anything V2 Small and MiDaS Small. Both take a normalized RGB image and return one value per pixel, higher when closer, so the same code serves both:

1. The frame is resized to the size of the engine, which is read from the engine itself (280 × 518 for Depth Anything, 256 × 256 for MiDaS), and normalized with the ImageNet values.
2. The engine runs on the GPU.
3. The result is resized to the frame on the GPU.
4. It is multiplied by one constant, set on the first usable frame so that its largest value is 255.

**Why one constant?** Stretching each frame to its own minimum and maximum would change what a depth value means each time the scene changes. The scale learned on earlier frames would no longer apply.

The networks can still drift between frames, so distances are most reliable while a fully visible person is in view.

To change the model, set `depth_model.engine_path` and `depth_model.initial_scale` in the settings.

## TensorRT

[`TrtModel`](../src/assistant/trt_model.py) allocates the input and output on the GPU once, then reuses them for every frame. It uses the binding functions of TensorRT 8. TensorRT 10 removed `get_binding_shape`, `binding_is_input` and `execute_async_v2`, and replaced them with `get_tensor_name`, `set_tensor_address` and `execute_async_v3`.

## See also

- [Architecture](architecture.md)
- [Distance and speed](guidance-algorithm.md)
