"""Run probes inside the selected Python environment, away from the launcher."""

import argparse
import gc
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

PREFIX = "PARALLAX_RESULT "


class UnsupportedRocmTarget(RuntimeError):
    """A build mismatch detected before running any GPU kernels."""


def emit(**fields):
    print("\n" + PREFIX + json.dumps(fields, allow_nan=False), flush=True)


def check(name, fn, advice, *, optional=False):
    try:
        detail = fn()
    except Exception as exc:  # noqa: BLE001 - isolate third-party model errors
        # Keep raw tracebacks, local paths and download URLs out of reports.
        traceback.print_exc()
        if isinstance(exc, UnsupportedRocmTarget):
            advice = str(exc)
        elif "libcuda.so" in str(exc):
            advice = "The runtime cannot find the CUDA driver library. Check GPU access and library paths."
        elif "out of memory" in str(exc).lower():
            advice = "Free GPU memory and retry with other GPU workloads stopped."
        emit(name=name, status="warn" if optional else "fail", detail=f"{type(exc).__name__}. {advice}")
        return False
    emit(name=name, status="pass", detail=detail or "Passed")
    return True


def packages(backend, docker):
    import platform
    from importlib.metadata import PackageNotFoundError, version

    from packaging.version import Version

    from launcher.installer import APP, requirements, wheel_source

    expected = {}
    for path in requirements(APP, backend):
        for line in path.read_text().splitlines():
            name, sep, pin = line.partition("#")[0].strip().partition("==")
            if sep and name not in ("opencv-python", "py-spy"):
                expected[name] = pin.strip().replace(
                    "cu128", wheel_source(backend, platform.machine())
                )
    changes = []
    for name, pin in expected.items():
        if docker and backend == "CUDA" and name in ("torch", "torchvision"):
            continue  # The image uses NVIDIA's preinstalled pair.
        try:
            installed = version(name)
        except PackageNotFoundError:
            installed = "missing"
        if installed == "missing" or Version(installed) != Version(pin):
            changes.append(f"{name} {installed} (expected {pin})")
    emit(
        name="Package versions",
        status="warn" if changes else "pass",
        detail=", ".join(changes) or "Matches the runtime pins",
    )


def imports():
    from importlib import import_module

    import cv2
    import torch

    # Register the Apple compatibility hook before importing SAM.
    for module in (
        "web.field.sam3_tracker",
        "sam3",
        "sam2",
        "fastapi",
        "ultralytics",
        "pupil_apriltags",
    ):
        import_module(module)

    return f"Python {sys.version.split()[0]}, torch {torch.__version__}, OpenCV {cv2.__version__}"


def check_rocm_target(cuda):
    # A visible /dev/kfd doesn't imply that this wheel includes the GPU's ISA.
    # A missing code object can abort the interpreter on the first allocation.
    arch = getattr(cuda.get_device_properties(0), "gcnArchName", "").split(":")[0]
    targets = {name.split(":")[0] for name in cuda.get_arch_list()}
    if (
        re.fullmatch(r"gfx[0-9a-f]+", arch)
        and targets
        and all(re.fullmatch(r"gfx[0-9a-f]+", target) for target in targets)
        and arch not in targets
    ):
        raise UnsupportedRocmTarget(
            f"PyTorch has no ROCm kernels for {arch}. Select a supported GPU "
            "with ROCR_VISIBLE_DEVICES or install a compatible PyTorch build."
        )


def accelerator(expected):
    import torch
    import torchvision

    from web.device import best_device, gpu_free_total_bytes

    device = best_device()
    actual = {
        "mps": "MPS",
        "cpu": "CPU",
        "cuda": "ROCm" if torch.version.hip else "CUDA",
    }[device]
    if actual != expected:
        raise RuntimeError(f"Expected {expected}, torch selected {actual}")
    if actual == "ROCm":
        check_rocm_target(torch.cuda)
    if (torch.ones(8, device=device) * 2).sum().item() != 16:
        raise RuntimeError("GPU arithmetic failed")
    # Apple uses the CPU torchvision fallback for kernels without a Metal build.
    target = "cpu" if device == "mps" else device
    kept = torchvision.ops.nms(
        torch.tensor([[0.0, 0.0, 1.0, 1.0]], device=target),
        torch.ones(1, device=target),
        0.5,
    )
    if kept.tolist() != [0]:
        raise RuntimeError("torchvision NMS failed")
    free, total = gpu_free_total_bytes(device)
    name = torch.cuda.get_device_name() if device == "cuda" else "Apple Metal"
    return f"{actual} · {name} · {free / 2**30:.1f} of {total / 2**30:.1f} GiB free"


def check_gemma():
    """Run in the judge's own Transformers environment and warm the model cache."""
    from PIL import Image

    from web.frc_judge.server import (
        DEFAULT_MODEL,
        Gemma4JudgeBackend,
        resolve_adapter_dir,
    )

    adapter = resolve_adapter_dir(os.getenv("FRC_JUDGE_ADAPTER"))
    if adapter is None:
        raise RuntimeError(
            "Missing FRC Judge LoRA adapter. Run git lfs pull on the host."
        )
    judge = Gemma4JudgeBackend(
        model=os.getenv("FRC_JUDGE_MODEL", DEFAULT_MODEL), adapter=str(adapter)
    )
    judge.answer(
        {},
        {"crop": Image.new("RGB", (128, 64))},
        {"test": {"criteria": {"team": "2102", "none": "unreadable"}}},
    )
    print("Local Gemma FRC Judge passed.")


def judge(models):
    python = Path(os.getenv("FRC_JUDGE_VENV", ".venv-gemma4")) / "bin/python"
    args = (
        ["-m", "launcher.diagnostics", "--judge"]
        if models
        else [
            "-c",
            "import peft, torch; from transformers import AutoModelForMultimodalLM, AutoProcessor",
        ]
    )
    subprocess.run([str(python), *args], check=True)


def test_image():
    import numpy as np

    image = np.zeros((256, 256, 3), dtype=np.uint8)
    image[64:192, 64:192] = 255
    return image


def detector():
    from ultralytics import YOLO

    from launcher.weights import MAIN
    from web.device import place_detector

    model = place_detector(YOLO(MAIN))
    if len(model(test_image(), imgsz=320, verbose=False)) != 1:
        raise RuntimeError("Unexpected detector output")
    return "Main-view detector inference passed"


def track():
    import cv2

    from web.device import best_device
    from web.field.sam3_checkpoint import resolve_sam3_checkpoint
    from web.field.sam3_tracker import Sam3FieldTracker
    from web.job_config import JobConfig

    multiplex = JobConfig().sam3_multiplex
    checkpoint = resolve_sam3_checkpoint(multiplex=multiplex)
    tracker = Sam3FieldTracker(
        checkpoint=checkpoint, multiplex=multiplex, device=best_device()
    )
    with tempfile.TemporaryDirectory() as frames:
        image = test_image()
        for i in range(2):
            cv2.imwrite(f"{frames}/{i:05d}.jpg", image)
        result = tracker.track(frames, prompt_idx=0, prompt_boxes=[(64, 64, 192, 192)])
        if not all(result.get(i) for i in range(2)):
            raise RuntimeError("SAM did not track the test object across both frames.")
    return "Tracked a test object across two frames"


def digits():
    from web.field.window_student import StudentReader

    student = StudentReader()
    try:
        image = test_image()
        if (
            len(student.detect([image])) != 1
            or len(student.read([image], [["2102", "3128"]], [None])) != 1
        ):
            raise RuntimeError("Unexpected reader output")
    finally:
        student.close()
    return "Bumper detector and PARSeq inference passed"


def run(backend, local, models=False, docker=False):
    from web.cpu_budget import seed_omp_env

    seed_omp_env()
    if backend == "ROCm":
        from web.rocm_attention import install

        install()
    tools = [p for p in ("ffmpeg", "tesseract", "deno") if not shutil.which(p)]
    emit(
        name="System tools",
        status="warn" if tools else "pass",
        detail="Missing " + ", ".join(tools)
        if tools
        else "FFmpeg, Tesseract and Deno found",
    )
    if not check(
        "Scorer imports", imports, "Install or repair the tracking dependencies."
    ):
        return False
    packages(backend, docker)
    if not check(
        backend,
        lambda: accelerator(backend),
        "Check driver access and the installed torch build.",
    ):
        return False
    passed = True
    if models:
        from launcher.weights import check_weights
        from web.device import release_gpu_cache

        if not check(
            "Model files",
            lambda: check_weights(local=local),
            "Fetch missing weights with Install.",
        ):
            return False
        from web.job_config import JobConfig

        passed = check("Detector", detector, "Check the main-view detector and GPU.")
        gc.collect()
        release_gpu_cache()
        optional = JobConfig().tracking_backend != "sam3"
        masks = check(
            "SAM 3", track, "Check SAM 3 access, checkpoint and GPU memory.", optional=optional
        )
        passed = passed and (optional or masks)
        gc.collect()
        release_gpu_cache()
        passed = (
            check("PARSeq", digits, "Check the detector and digit weights.") and passed
        )
    if local:
        passed = (
            check(
                "Local Gemma" if models else "Gemma imports",
                lambda: judge(models),
                "Check the judge environment, model access and available GPU memory.",
            )
            and passed
        )
    return passed


def main():
    from dotenv import load_dotenv

    load_dotenv(".env")
    parser = argparse.ArgumentParser()
    parser.add_argument("--judge", action="store_true")
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--models", action="store_true")
    parser.add_argument("--docker", action="store_true")
    parser.add_argument("--backend", choices=["CUDA", "ROCm", "MPS"])
    args = parser.parse_args()
    if args.judge:
        check_gemma()
        return
    if not run(args.backend, args.local, args.models, args.docker):
        sys.exit(1)


if __name__ == "__main__":
    main()
