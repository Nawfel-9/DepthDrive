"""Export MiDaS Small to ONNX.

    python scripts/export_midas.py
    trtexec --onnx=models/midas_small.onnx --saveEngine=models/midas_small.engine --fp16
"""

from pathlib import Path

import torch

OUTPUT = Path("models/midas_small.onnx")


def main():
    model = torch.hub.load("intel-isl/MiDaS", "MiDaS_small").eval()
    OUTPUT.parent.mkdir(exist_ok=True)
    torch.onnx.export(model, torch.rand(1, 3, 256, 256), str(OUTPUT), opset_version=11,
                      input_names=["input"], output_names=["output"])
    print(f"Saved {OUTPUT}. Next: convert it with trtexec (see the top of this file).")


if __name__ == "__main__":
    main()
