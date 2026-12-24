import tensorrt as trt
import torch


class TrtModel:
    """
    Runs a TensorRT engine that has one input and one output.

    Uses the binding functions of TensorRT 8 (JetPack 4.6 and later), which
    TensorRT 10 replaced with execute_async_v3 and set_tensor_address.
    """

    def __init__(self, engine_path):
        with open(engine_path, "rb") as file, trt.Runtime(trt.Logger(trt.Logger.WARNING)) as runtime:
            self.engine = runtime.deserialize_cuda_engine(file.read())
        self.context = self.engine.create_execution_context()
        self.stream = torch.cuda.Stream()

        self.bindings = []
        for binding in self.engine:
            shape = tuple(self.engine.get_binding_shape(binding))
            buffer = torch.empty(shape, dtype=torch.float32, device="cuda")
            self.bindings.append(buffer.data_ptr())
            if self.engine.binding_is_input(binding):
                self.input = buffer
            else:
                self.output = buffer
        self.input_shape = tuple(self.input.shape)

    def __call__(self, x):
        """Returns the output on the GPU. The next call overwrites it."""
        self.input.copy_(x)
        self.context.execute_async_v2(bindings=self.bindings, stream_handle=self.stream.cuda_stream)
        self.stream.synchronize()
        return self.output
