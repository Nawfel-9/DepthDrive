# Frame Processing Pipeline

> [← README](../README.md)

## The Main Loop

`DrivingAssistant.run()` in [`src/application.py`](../src/application.py) is a simple `while True` that reads one frame, processes it, displays it, checks for `q`, then optionally sleeps to hit the target FPS.

```mermaid
flowchart TD
    Start(["run() called"]) --> Read["camera.get_frame()"]
    Read --> Valid{ret == True?}
    Valid -->|No| End(["break — end of video or camera error"])
    Valid -->|Yes| Process["_process_frame(frame)"]
    Process --> Display["_display_frame(frame)"]
    Display --> Key["cv2.waitKey(1)"]
    Key --> Quit{key == 'q'?}
    Quit -->|Yes| Cleanup["_cleanup()\ncamera.release()\nbenchmark_logger.close()"]
    Cleanup --> End2(["exit"])
    Quit -->|No| Sleep["optional sleep\nif loop ran faster\nthan target FPS"]
    Sleep --> Read
```

---

## _process_frame — Detection & Depth

`_process_frame` runs the two AI models and then fuses their outputs to update the scale factor.

```mermaid
flowchart TD
    Start(["_process_frame(frame)"]) --> DetCheck{detector enabled\nAND frame_count % N == 0?}

    DetCheck -->|Yes| Track["ObjectDetector.track_objects(frame)\nYOLO11n-seg + ByteTracker"]
    Track --> SaveDet["last_detection_results = results[0]"]

    DetCheck -->|No — skip this frame| SaveDet2["reuse last_detection_results\nstale by at most N-1 frames"]

    SaveDet --> DepCheck{depth_estimator\nenabled?}
    SaveDet2 --> DepCheck

    DepCheck -->|Yes| Depth["DepthEstimator.estimate_depth(frame)\npreprocess → TrtModel → interpolate → normalize"]
    Depth --> SaveDepth["last_depth_map = depth_map\nlast_depth_ms = inference_ms"]

    DepCheck -->|No| Fuse

    SaveDepth --> Fuse{both results\navailable?}
    Fuse -->|Yes| Scale["update_scale_factor(...)\ntry to find person → update S"]
    Fuse -->|No| Done(["return"])
    Scale --> Done
```

**Key design choice:** Detection and depth run independently. Depth always runs at full frame rate. Detection can be throttled via `process_every_n_frames` in the config (e.g., `2` = run detection on every other frame). Stale detection results are reused in skipped frames.

---

## _display_frame — Annotation & Render

`_display_frame` never modifies `frame` in-place. It starts with `frame.copy()` → annotates → resizes → shows.

```mermaid
flowchart TD
    Start(["_display_frame(frame)"]) --> Copy["annotated_frame = frame.copy()"]
    Copy --> HasDet{last_detection_results\navailable?}

    HasDet -->|Yes| Plot["results.plot(conf=False, labels=False)\ndraws YOLO segmentation overlays"]
    Plot --> HasDepth{last_depth_map\navailable?}

    HasDepth -->|Yes| DrawObj["draw_object_details(\n  frame, results, depth_map,\n  scale_factor, track_history,\n  distance_buffer, intrinsics\n)"]
    HasDepth -->|No| FPS

    DrawObj --> FPS["compute FPS = 1 / Δt"]
    HasDet -->|No| FPS

    FPS --> Log["BenchmarkLogger.log(frame_count, fps, depth_ms)"]
    Log --> HUD["draw_debug_text(frame, fps, scale_factor)\nFPS + scale factor overlay"]
    HUD --> Resize["resize_with_aspect_ratio(frame, display_width)"]
    Resize --> Show["cv2.imshow('Advanced Driving Assistance', frame)"]
    Show --> Tick["frame_count += 1"]
    Tick --> Done(["return"])
```

---

## Per-Object Loop (inside draw_object_details)

For each tracked object in the frame, `draw_object_details` computes distance, updates the track trail, then draws the label.

```mermaid
flowchart TD
    Start(["for each box in results.boxes"]) --> HasID{box.id\nnot None?}
    HasID -->|No — untracked| Skip(["skip"])
    HasID -->|Yes| GetMask["extract mask\nmasks.data[i].cpu().numpy()"]

    GetMask --> GetDepth["get_depth_from_mask(mask, depth_map)\nmedian depth under mask pixels"]
    GetDepth --> Convert["convert_to_meters(depth_value, scale_factor)\n= S / depth_value"]
    Convert --> Buffer["append to distance_buffer[tracker_id]\ndeque maxlen=10"]
    Buffer --> Smooth["smoothed_distance = mean(buffer)"]

    Smooth --> Center["center_point_2d = mid-point of xyxy bbox"]
    Center --> Reproject["reproject_to_3d(u, v, smoothed_distance, intrinsics)\n→ (X, Y, Z) in meters"]
    Reproject --> Speed["get_smoothed_speed(tracker_id, pos_3d, pos_2d, frame_time)\nframe_time = position in the video, or capture time for a live camera"]

    Speed --> Trail["update track_history[tracker_id]\ncv2.polylines — cyan trail"]
    Trail --> Label["build label string:\n'ID: N | 2.4m | 12.3 km/h'"]
    Label --> Draw["cv2.rectangle (black bg)\ncv2.putText (green text)"]
    Draw --> Next(["next object"])
```

---

## FPS Measurement

FPS is computed from wall-clock time between successive calls to `_display_frame`, not from `cv2.waitKey`. This means it measures the true throughput including model inference, not just the display loop.

```python
# In _display_frame (application.py)
new_frame_time = time.time()
fps = 1 / (new_frame_time - self.prev_frame_time + 1e-6)   # +1e-6 avoids div-by-zero on first frame
self.prev_frame_time = new_frame_time
```

The `1e-6` guard prevents a divide-by-zero on the very first frame when `prev_frame_time` was set in `_initialize_state` to `time.time()` at construction time, which may be essentially identical to the first `_display_frame` call.

---

## See Also

- [Architecture](architecture.md) — component map and where state lives
- [Guidance Algorithm](guidance-algorithm.md) — what `update_scale_factor` and `draw_object_details` actually compute
- [Models & Inference](models-and-inference.md) — how detection and depth estimation work internally
