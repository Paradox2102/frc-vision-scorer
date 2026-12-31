"""Hear the announcer with a small model in this process, on any chip.

Whisper (large-v3-turbo) writes the words down, with their times. It takes 2.4 GB at most and nothing has to be started beside the engine.
"""

import gc
import subprocess

import numpy as np
import torch

from web.device import best_device, release_gpu_cache

NAME, RATE = "openai/whisper-large-v3-turbo", 16000
BESIDE = 6.0  # free GB: 2.8 for this, 2.4 for the engine, the rest for whatever else uses the card


def sound(path):
    """Mono sound of a recording, 16,000 samples a second."""
    done = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-protocol_whitelist", "file", "-i", str(path), "-vn", "-ac", "1", "-ar", str(RATE), "-f", "s16le", "-"], capture_output=True)
    if done.returncode:
        raise RuntimeError(f"No sound from {path}: {done.stderr.decode(errors='replace').strip()[-300:]}")
    return np.frombuffer(done.stdout, np.int16).astype(np.float32) / 32768


def ordered(chunks):
    """[[start, end, word]] from the pipeline's chunks: no gaps in the times, never backwards."""
    out, last = [], 0.0
    rows = [(*(c.get("timestamp") or (None, None)), str(c.get("text") or "").strip()) for c in chunks or []]
    rows = [r for r in rows if r[2]]
    for i, (a, b, word) in enumerate(rows):
        a = out[-1][1] if a is None and out else a or 0.0
        b = b if b is not None else rows[i + 1][0] if i + 1 < len(rows) and rows[i + 1][0] is not None else a
        a = max(float(a), last)
        last = a
        out.append([round(a, 2), round(max(float(b), a), 2), word])
    return out


def room(device=None):
    """Can it listen while the engine watches? Only on a graphics card with memory to spare. Else it has to wait its turn."""
    return (device or best_device()).startswith("cuda") and torch.cuda.mem_get_info()[0] > BESIDE * 2**30


class Ear:
    def __init__(self, device=None):
        from huggingface_hub import snapshot_download
        from transformers import pipeline

        self.device = device or best_device()
        if self.device != "cpu":  # what the engine no longer uses: Metal holds on to 5 to 7 GB after a match
            gc.collect()
            release_gpu_cache()
        kind = torch.float32 if self.device == "cpu" else torch.float16
        try:
            source = snapshot_download(NAME, local_files_only=True)  # no question to the hub when it is there
        except Exception:
            source = NAME
        self.pipe = pipeline("automatic-speech-recognition", model=source, dtype=kind, device=self.device)
        # Times of words need the decoder's look at the sound. The encoder's own maps are not needed and are 3 GB.
        encoder = self.pipe.model.get_encoder()
        forward = encoder.forward
        encoder.forward = lambda *a, **k: forward(*a, **{**k, "output_attentions": False})

    def listen(self, path, hint=""):
        """[[start, end, word]] of a recording. ``hint``: names and terms it should spell right."""
        extra = {"task": "transcribe", "language": "en"}
        if hint:
            extra["prompt_ids"] = self.pipe.tokenizer.get_prompt_ids(hint, return_tensors="pt").to(self.device)
        samples = sound(path)
        if not len(samples):
            return []
        got = self.pipe({"raw": samples, "sampling_rate": RATE}, chunk_length_s=30, stride_length_s=5, batch_size=1, return_timestamps="word", generate_kwargs=extra, ignore_warning=True)
        return ordered(got.get("chunks"))
