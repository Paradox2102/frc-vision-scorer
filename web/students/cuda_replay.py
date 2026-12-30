"""CUDA replay for fixed-shape crop batches. Reader instances serialize access."""

from threading import Lock

import torch

_CAPTURE_LOCK = Lock()


class CudaReplay:
    """Capture a tensor-only forward pass including pinned host-to-device copies.

    Fill the tensors in host before calling run. Graph inputs and model parameters
    must stay alive at fixed addresses. run performs a blocking copy back to CPU
    before the caller may write to the input buffers again.
    """

    def __init__(self, device, forward, *host):
        self.host = host
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        # Different reader instances may warm up simultaneously. CUDA graph
        # capture must not overlap another capture in the same process.
        with _CAPTURE_LOCK, torch.cuda.stream(stream):
            self.inputs = tuple(x.to(device) for x in host)
            for _ in range(2):
                forward(*self.inputs)
            stream.synchronize()
            self.graph = torch.cuda.CUDAGraph()
            # Avoid emptying the application's CUDA cache and synchronizing
            # the whole device every time a new batch size is captured.
            self.graph.capture_begin(capture_error_mode="thread_local")
            try:
                for target, source in zip(self.inputs, self.host, strict=True):
                    target.copy_(source, non_blocking=True)
                self.output = forward(*self.inputs)
            finally:
                self.graph.capture_end()

    def run(self):
        self.graph.replay()
        return self.output.cpu().numpy()
