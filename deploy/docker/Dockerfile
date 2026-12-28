# Build with deploy/ as context. The checkout, weights and API keys stay on the host.
FROM ghcr.io/astral-sh/uv:0.10.0 AS uv
FROM denoland/deno:bin-2.5.6 AS deno
FROM nvcr.io/nvidia/pytorch:25.12-py3

COPY --from=uv /uv /usr/local/bin/uv
COPY --from=deno /deno /usr/local/bin/deno
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        build-essential git ffmpeg curl ca-certificates util-linux pkg-config clang \
        libopencv-dev libsqlite3-dev libavformat-dev libavcodec-dev libavutil-dev libswscale-dev zlib1g-dev \
        tesseract-ocr tesseract-ocr-eng libgl1 libglib2.0-0t64 \
    && rm -rf /var/lib/apt/lists/*
COPY docker/install-blood.sh /tmp/install-blood.sh
RUN sh /tmp/install-blood.sh && rm /tmp/install-blood.sh
ENV PATH=/opt/blood:$PATH BLOOD_CC=clang PARALLAX_CONTAINER_BACKEND=CUDA

# Keep NVIDIA's matched torch, torchvision and Triton (including GB10 kernels).
# Drop the RunPod CUDA index and direct pins, then exclude transitive replacements
# and the GUI OpenCV package pulled in by Ultralytics. AprilTags builds from
# source on arm64. SAM 2's optional CUDA extension needs no build here.
ENV VIRTUAL_ENV=/opt/parallax \
    PATH=/opt/parallax/bin:${PATH} \
    UV_NO_CACHE=1
COPY runpod/requirements-runpod*.txt /tmp/requirements/
WORKDIR /tmp/requirements
RUN uv venv --python /usr/bin/python3 --system-site-packages "$VIRTUAL_ENV" \
    && sed -E '/^(--extra-index-url|torch==|torchvision==|py-spy==)/d' requirements-runpod.txt > runtime.txt \
    && printf '%s\n' torch torchvision triton opencv-python > exclude.txt \
    && uv pip install --excludes exclude.txt -r runtime.txt wheel \
    && SAM2_BUILD_CUDA=0 uv pip install --no-deps --no-build-isolation -r requirements-runpod-git.txt \
    && python -c "import torch, torchvision, cv2, ultralytics, pupil_apriltags, sam2, sam3; print(torch.__version__, torch.version.cuda, cv2.__version__)"

# Gemma requires a newer Transformers than the tracking environment. The
# default bf16 judge shares NVIDIA's torch and has no bitsandbytes dependency.
ENV FRC_JUDGE_VENV=/opt/gemma4
COPY runpod/requirements-gemma-judge.txt ./
RUN uv venv --python /usr/bin/python3 --system-site-packages "$FRC_JUDGE_VENV" \
    && sed -E '/^(--extra-index-url|torch==|torchvision==|bitsandbytes==)/d' requirements-gemma-judge.txt > judge.txt \
    && uv pip install --python "$FRC_JUDGE_VENV/bin/python" --excludes exclude.txt -r judge.txt \
    && "$FRC_JUDGE_VENV/bin/python" -c "import peft, torch; from transformers import AutoModelForMultimodalLM, AutoProcessor; print(torch.__version__)"

WORKDIR /workspace/frc
ENV HOME=/home/parallax HF_HOME=/home/parallax/.cache/huggingface PYTHONUNBUFFERED=1
EXPOSE 8004
CMD ["bash", "deploy/docker/native.sh", "--serve"]
