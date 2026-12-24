import csv
from datetime import datetime
from pathlib import Path
from statistics import mean, median


class BenchmarkLogger:
    """Saves the speed of every frame to a CSV file, and a summary of each run to another."""

    def __init__(self, engine_path, folder="logs"):
        self.model_name = Path(engine_path).stem
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        path = self.folder / f"run_{self.model_name}_{datetime.now():%Y-%m-%d_%H-%M-%S}.csv"
        self.file = path.open("w", newline="")
        self.writer = csv.writer(self.file)
        self.writer.writerow(["timestamp", "frame", "app_fps", "depth_inference_ms"])
        self.fps = []
        self.depth_ms = []

    def log(self, frame_number, fps, depth_ms):
        self.writer.writerow([datetime.now().isoformat(), frame_number, f"{fps:.2f}", f"{depth_ms:.4f}"])
        self.fps.append(fps)
        self.depth_ms.append(depth_ms)

    def close(self):
        self.file.close()
        if not self.fps:
            return
        path = self.folder / "benchmark_summary.csv"
        is_new = not path.exists()
        with path.open("a", newline="") as file:
            writer = csv.writer(file)
            if is_new:
                writer.writerow(["timestamp", "model_name", "total_frames", "avg_fps", "median_fps",
                                 "avg_depth_ms", "median_depth_ms"])
            values = (mean(self.fps), median(self.fps), mean(self.depth_ms), median(self.depth_ms))
            writer.writerow([f"{datetime.now():%Y-%m-%d %H:%M:%S}", self.model_name, len(self.fps),
                             *(f"{value:.2f}" for value in values)])
        print(f"Summary added to {path}")
