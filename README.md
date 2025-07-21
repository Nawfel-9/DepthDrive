# Real-Time 3D Road Perception for NVIDIA Jetson

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![Framework](https://img.shields.io/badge/Framework-PyTorch-orange.svg)
![Platform](https://img.shields.io/badge/Platform-NVIDIA%20Jetson-brightgreen.svg)
![License](https://img.shields.io/github/license/nawfel-9/YOUR_REPOSITORY)

A real-time perception system designed for NVIDIA Jetson devices that detects road objects, estimates their distance in meters, and calculates their speed in km/h using a single camera.

<br>

<p align="center">
  <img src="data/screenshot.png" alt="Project Demo" width="90%"/>
</p>

---

## I. Features

* **Real-time Object Detection & Tracking**: Utilizes a TensorRT-optimized **YOLOv8n-seg** model to detect, segment, and track objects like cars, pedestrians, and bikes.
* **Monocular Depth Estimation**: Employs a TensorRT-optimized **Depth Anything V2** or **MiDaS** model to generate a dense depth map from a single camera feed.
* **Metric Distance Estimation**: A novel dynamic calibration algorithm uses detected persons as a real-world "ruler" to convert relative depth into an accurate metric distance (meters).
* **Speed Estimation**: Calculates the real-time speed (km/h) of tracked objects based on their change in 3D position over time.
* **Optimized for Jetson**: The entire pipeline is designed to run efficiently on NVIDIA Jetson platforms, leveraging TensorRT for GPU acceleration.
* **Modular & Configurable**: Key parameters such as camera source, model paths, and performance targets are easily adjustable in a central `yaml` configuration file.

---

## II. Tech Stack

* **Python 3.8+**
* **PyTorch**: For model handling and GPU operations.
* **TensorRT**: For high-performance inference on NVIDIA GPUs.
* **OpenCV**: For camera I/O and image processing.
* **Ultralytics**: For the YOLOv8 object detection model.
* **Hugging Face Transformers**: For the Depth Anything V2 depth estimation model.
* **NumPy**: For efficient numerical calculations.

---

## III. System Architecture

The application operates through a sequential pipeline for each frame:

1.  **Camera Input**: Captures a frame from a video file or a live camera.
2.  **Detection & Tracking**: The frame is passed to YOLOv8, which identifies objects and assigns a persistent tracking ID to each one.
3.  **Depth Estimation**: The same frame is passed to the depth model to create a corresponding depth map.
4.  **Fusion & Guidance**: The core logic combines the detection masks with the depth map to calculate a median depth for each object. This is used to compute the object's 3D position, distance, and speed.
5.  **Visualization**: The final frame is annotated with bounding boxes, tracking trails, and text overlays showing the calculated distance and speed for each object.

---

## IV. Installation & Setup

Follow these steps to set up and run the project on your supported device (NVIDIA Jetson or a desktop with an NVIDIA GPU).

### 1. Prerequisites

* An NVIDIA Jetson device or a desktop PC with an NVIDIA GPU.
* **For Jetson**: JetPack 4.6 or higher installed.
* **For Desktop**: CUDA and TensorRT installed.
* A webcam or a video file for input.

### 2. Clone the Repository

```bash
git clone [https://github.com/nawfel-9/YOUR_REPOSITORY.git](https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git)
cd YOUR_REPOSITORY
```

### 3\. Setup Python Environment

This project requires a specific version of PyTorch that matches your hardware's CUDA version.

1.  **Create a Virtual Environment**:

    ```bash
    python3 -m venv env
    source env/bin/activate
    ```

2.  **Install PyTorch**:
    **Do not** install PyTorch from `requirements.txt`. You must install the correct version for your system first.

      * **For NVIDIA Jetson**: Find your JetPack version and install the corresponding PyTorch wheel from the [official NVIDIA forums](https://forums.developer.nvidia.com/t/pytorch-for-jetson/72048).
      * **For Desktop**: Follow the instructions on the [official PyTorch website](https://pytorch.org/get-started/locally/) to install PyTorch with your specific CUDA version.

3.  **Install Project Dependencies**:
    Once PyTorch is installed correctly, install the remaining packages:

    ```bash
    pip install -r requirements.txt
    ```

### 4\. Prepare the AI Models

The project uses scripts to convert the base models into a high-performance TensorRT (`.engine`) format.

1.  **Export YOLOv8 Model**:
    This script reads the YOLO model path from your config file and creates the `.engine` file.

    ```bash
    python export_yolo_model.py
    ```

    *Note: If you change the YOLO model version in `main_config.yaml`, re-run this script.*

2.  **Export MiDaS Depth Model**:

      * First, **download the MiDaS v2.1 Small model** (`model-small.pt` or `midas_v21_small-70d6b9c8.pt`).
      * Place the downloaded `.pth` file inside the `models/` directory.
      * Then, run the export script:
        ```bash
        python export_midas_model.py
        ```

### 5\. Configure the Application

Before running, verify all paths and settings in the main configuration file.

  * Open `configs/main_config.yaml`.
  * Ensure the `weights_path` for `detection_model` and `engine_path` for `depth_model` correctly point to the `.engine` files you just created.
  * Check that the camera `source` points to your video file (`.mp4`) or webcam ID.

-----

## V. Usage

Once the setup is complete, run the application from the project's root directory using the following command:

```bash
python -m src.main
```

Press `q` in the display window to quit the application.

-----

## ⚖️ Limitations & Future Work

  * **Experimental Accuracy**: The metric distance and speed estimations are highly dependent on the quality of the depth model and the accuracy of the camera calibration. The results should be considered a proof-of-concept and not relied upon for real-world safety.
  * **Camera Calibration**: For accurate results, you **must** calibrate your camera and update the `base_` parameters in `/src/assistant/intrinsics.py`. The current values are placeholders.
  * **Performance**: While optimized, performance can vary. For higher FPS, consider reducing the camera resolution or implementing a multi-threaded pipeline.
  * **Future Work**:
      * Implement a more robust sensor fusion approach (e.g., with IMU data).
      * Train a custom detection model on a dedicated road-scene dataset.
      * Perform rigorous statistical validation of the system's accuracy against a ground-truth sensor like LiDAR.
  * **Hardware**: We could use a better hardware as a last resort, for example an actual desktop with dedicated GPU for performance, and a stereo camera which is the most crucial and biggest upgrade we can do as it will remove the need of a heavy depth model and get accurate distance data.

-----

## 🤝 Contributing

Contributions, issues, and feature requests are welcome\! Feel free to contact me at:
nawfel.elkhamkhoumi2004@gmail.com

-----

## 📄 License

This project is licensed under the MIT License. See the `LICENSE` file for more details.

```
```