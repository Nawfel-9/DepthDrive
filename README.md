# DepthDrive

Distance and speed of people and cars from a single camera, in real time, for NVIDIA Jetson.

**[Read the project report](https://nawfel-9.github.io/DepthDrive/)** · [Lire le rapport en français](https://nawfel-9.github.io/DepthDrive/fr/)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/preview-dark.png">
  <img src="docs/preview-light.png" alt="A road scene: objects are outlined, depth is estimated, and distances in meters are shown on a map">
</picture>

The three steps applied to every frame.

A detector (YOLO11) finds and follows the objects, and a neural network (Depth Anything V2 or MiDaS) estimates relative depth. People, whose height is roughly known, act as rulers that turn depth into meters.

## Results on a simulated scene

| Measure | Result |
|---|---|
| Car at 20 m, once a person has been seen | 20.1 m |
| Time to reach 5% accuracy | about 1.5 s |
| Car at 30 km/h driving towards the camera | 30.0 km/h with exact depth, 29.3 km/h with noise |

These values test the calculation only. The neural networks add errors that have not been measured against real distances. **Do not use DepthDrive for safety decisions.**

## Quick start

You need a Jetson, or a computer with an NVIDIA card, CUDA and TensorRT 8. The [installation guide](https://nawfel-9.github.io/DepthDrive/guide/install/) explains how to prepare the two models.

```bash
git clone https://github.com/Nawfel-9/DepthDrive
cd DepthDrive
pip install -r requirements.txt
python -m src.main             # settings in configs/main_config.yaml, q to quit
python -m pytest tests         # needs no camera and no model
```

## Structure

| Path | Content |
|---|---|
| `src/application.py` | main loop |
| `src/assistant/` | camera, detection, depth, distance and speed, drawing |
| `scripts/` | export of the models |
| `configs/main_config.yaml` | all settings |
| `docs/` | source of the report and developer notes |

## Documentation

- **[Project report](https://nawfel-9.github.io/DepthDrive/)**, in English and [French](https://nawfel-9.github.io/DepthDrive/fr/): method, figures, measured results and limits.
- Developer notes: [architecture](docs/architecture.md), [frame pipeline](docs/frame-pipeline.md), [distance and speed](docs/guidance-algorithm.md), [models](docs/models-and-inference.md), [camera calibration](docs/camera-and-calibration.md).

## Authors

[Naoufal El Khamkhoumi](https://github.com/Nawfel-9) · [naoufal.elkhamkhoumi@gmail.com](mailto:naoufal.elkhamkhoumi@gmail.com)

Released under the [MIT license](LICENSE).
