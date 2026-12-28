"""Read model-library metadata or exercise a single accelerator kernel.

The launcher checks wheel targets before requesting the kernel operation.
No torch kernel runs during discovery on a potentially unsupported ROCm ISA.
"""
import json
import platform
import sys


def inspect():
    from importlib.metadata import distributions

    import cv2
    import torch
    import sam2
    import sam3
    import ultralytics
    import pupil_apriltags

    info = {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "opencv": cv2.__version__,
        "packages": {p.name: p.version for p in distributions() if p.name},
        "backend": "cpu",
    }
    if torch.cuda.is_available():
        info["backend"] = "ROCm" if torch.version.hip else "CUDA"
        info["device"] = torch.cuda.get_device_name(0)
        if torch.version.hip:
            info["target"] = getattr(torch.cuda.get_device_properties(0), "gcnArchName", "")
            info["arches"] = torch.cuda.get_arch_list()
    elif torch.backends.mps.is_available():
        info.update(backend="MPS", device="Apple Metal")
    return info


def tensor_test():
    import torch
    import torchvision

    device = "cuda" if torch.cuda.is_available() else "mps"
    target = "cpu" if device == "mps" else "cuda"
    arithmetic = (torch.ones(8, device=device) * 2).sum().item()
    kept = torchvision.ops.nms(
        torch.tensor([[0.0, 0.0, 1.0, 1.0]], device=target),
        torch.ones(1, device=target), 0.5,
    )
    if device == "cuda":
        free, total = torch.cuda.mem_get_info(0)
    else:
        total = int(torch.mps.recommended_max_memory())
        free = max(0, total - int(torch.mps.driver_allocated_memory()))
    return dict(total=total, free=free, arithmetic=arithmetic, kept=kept.tolist())


def gemma():
    import torch
    import peft
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    return {"torch": str(torch.__version__)}


if __name__ == "__main__":
    out, sys.stdout = sys.stdout, sys.stderr
    value = {"inspect": inspect, "test": tensor_test, "gemma": gemma}[sys.argv[1]]()
    print(json.dumps(value), file=out, flush=True)
