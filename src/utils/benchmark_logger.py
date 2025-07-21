import os
import csv
import numpy as np
from datetime import datetime

class BenchmarkLogger:
    """
    A simple logger to record performance metrics to a detailed CSV file and
    append a summary score to a master summary file at the end.
    """
    def __init__(self, log_dir="logs", model_name="unknown_model"):
        """
        Initializes the logger and creates a new, detailed log file for the run.
        """
        self.log_dir = log_dir
        self.model_name = os.path.basename(model_name).replace('.engine', '')
        self.fps_data = []
        self.depth_ms_data = []

        os.makedirs(self.log_dir, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        # This is the detailed log for the individual run
        self.run_log_path = os.path.join(self.log_dir, f"run_{self.model_name}_{timestamp}.csv")
        
        self.log_file = open(self.run_log_path, 'w', newline='')
        self.writer = csv.writer(self.log_file)
        
        self.writer.writerow(['timestamp', 'frame', 'app_fps', 'depth_inference_ms'])
        print(f"Benchmark logger initialized. Saving detailed run data to {self.run_log_path}")

    def log(self, frame_num, fps, depth_ms):
        """
        Writes a new row to the detailed log file and stores values for summary.
        """
        timestamp = datetime.now().isoformat()
        self.writer.writerow([timestamp, frame_num, f"{fps:.2f}", f"{depth_ms:.4f}"])
        
        self.fps_data.append(fps)
        if depth_ms > 0:
            self.depth_ms_data.append(depth_ms)

    def close(self):
        """Closes the run-specific log file and appends a summary to the master log."""
        if self.log_file:
            self.log_file.close()

        if not self.fps_data or not self.depth_ms_data:
            print("No data collected, skipping summary.")
            return

        # --- New Summary Saving Logic ---
        summary_log_path = os.path.join(self.log_dir, "benchmark_summary.csv")
        # Check if the summary file exists to determine if we need to write the header
        write_header = not os.path.exists(summary_log_path)

        # Open the master summary file in append mode
        with open(summary_log_path, 'a', newline='') as summary_file:
            summary_writer = csv.writer(summary_file)
            
            # Write header only if the file is new
            if write_header:
                summary_writer.writerow([
                    'timestamp', 'model_name', 'total_frames', 
                    'avg_fps', 'median_fps', 
                    'avg_depth_ms', 'median_depth_ms'
                ])
            
            # Calculate statistics
            avg_fps = np.mean(self.fps_data)
            median_fps = np.median(self.fps_data)
            avg_depth_ms = np.mean(self.depth_ms_data)
            median_depth_ms = np.median(self.depth_ms_data)
            total_frames = len(self.fps_data)

            # Write the summary data row for the current run
            summary_writer.writerow([
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                self.model_name,
                total_frames,
                f"{avg_fps:.2f}",
                f"{median_fps:.2f}",
                f"{avg_depth_ms:.2f}",
                f"{median_depth_ms:.2f}"
            ])
        
        print(f"\nRun complete. Benchmark summary appended to {summary_log_path}")