# In: src/assistant/trt_model.py
#
# NOTE: This wrapper uses the TensorRT 8.x binding API (get_binding_shape,
# binding_is_input, execute_async_v2), compatible with JetPack 4.6+.
# If you upgrade to TensorRT 10+, these APIs were removed — migrate to the
# new ITensor / IExecutionContext API (get_tensor_name, set_tensor_address,
# execute_async_v3).

import numpy as np
import torch
import tensorrt as trt


class TrtModel:
    """
    A generic wrapper for running a serialized TensorRT engine.

    Allocates device memory for all engine bindings on construction, then runs
    async inference on a dedicated CUDA stream.
    """

    def __init__(self, engine_path):
        self.logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, "rb") as f, trt.Runtime(self.logger) as runtime:
            self.engine = runtime.deserialize_cuda_engine(f.read())
        self.context = self.engine.create_execution_context()
        self.inputs, self.outputs, self.bindings = [], [], []
        self.stream = torch.cuda.Stream()

        self.output_shape = None

        for binding in self.engine:
            shape = self.engine.get_binding_shape(binding)
            size = trt.volume(shape)
            dtype = trt.nptype(self.engine.get_binding_dtype(binding))
            host_mem = np.empty(size, dtype=dtype)
            device_mem = torch.empty(size, dtype=torch.float32, device='cuda')
            self.bindings.append(int(device_mem.data_ptr()))
            if self.engine.binding_is_input(binding):
                self.inputs.append({'host': host_mem, 'device': device_mem})
            else:
                self.outputs.append({'host': host_mem, 'device': device_mem})
                self.output_shape = tuple(shape)

    def __call__(self, x):
        """Runs a single inference pass and returns the output as a NumPy array."""
        self.inputs[0]['device'].copy_(x.flatten())
        self.context.execute_async_v2(
            bindings=self.bindings,
            stream_handle=self.stream.cuda_stream
        )
        self.stream.synchronize()
        return self.outputs[0]['device'].cpu().numpy()
