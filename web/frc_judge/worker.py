"""Tensor-only Gemma 4 and Whisper worker for the Blood judge.

The parent owns HTTP, image/audio decoding, prompts, option probabilities and
word timing cleanup. Each JSON line describes the raw BGR or PCM tensors that
immediately follow it on stdin. Stdout is reserved for one model reply per line.
"""
from __future__ import annotations

import json
import os
import string
import sys


def _encoder_without_maps(model):
    # Forced word timestamps use decoder cross-attention only. Suppressing
    # encoder attention maps avoids retaining ~3 GB per Whisper chunk.
    encoder = model.get_encoder()
    forward = encoder.forward

    def without_maps(*args, **kwargs):
        kwargs["output_attentions"] = False
        return forward(*args, **kwargs)

    encoder.forward = without_maps


class Models:
    def __init__(self, cfg):
        import torch
        from transformers import AutoModelForMultimodalLM, AutoProcessor

        self.torch = torch
        self.device = torch.device(cfg["device"])
        self.asr_name = cfg["asr_name"]
        self.whisper = None
        model = cfg["model"]
        token = os.environ.get("HF_TOKEN") or None
        try:
            self.processor = AutoProcessor.from_pretrained(model, local_files_only=True)
            local = True
        except Exception:
            self.processor = AutoProcessor.from_pretrained(model, token=token)
            local = os.path.isdir(model)
        opts = dict(dtype=torch.bfloat16, local_files_only=local)
        if not local and token:
            opts["token"] = token
        if cfg["quantized"]:
            from transformers import BitsAndBytesConfig

            opts["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
            opts["device_map"] = {"": self.device.index or 0}
        else:
            opts["device_map"] = {"": str(self.device)}
        self.model = AutoModelForMultimodalLM.from_pretrained(model, **opts)
        if cfg["adapter"]:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, cfg["adapter"])
            if not cfg["quantized"]:
                self.model = self.model.merge_and_unload()
        self.model.eval()
        ids = [self.processor.tokenizer.encode(c, add_special_tokens=False)
               for c in string.ascii_uppercase]
        if any(len(x) != 1 for x in ids):
            raise ValueError("Gemma tokenizer requires single-token option letters")
        self.letters = torch.tensor([x[0] for x in ids], dtype=torch.long, device=self.device)

    def infer(self, req, source):
        import numpy as np
        from PIL import Image

        if req["op"] == "transcribe":
            pcm = source.read(req["bytes"])
            audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
            return self.transcribe(audio, req.get("prompt"), req.get("language"))

        images = []
        for width, height in req.get("shapes", []):
            raw = source.read(width * height * 3)
            bgr = np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 3)
            images.append(Image.fromarray(bgr[:, :, ::-1]))
        content = req["content"]
        for part in content:
            if part["type"] == "image":
                part["image"] = images[part["image"]]
        prompt = self.processor.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False,
        )
        torch = self.torch
        if req["op"] == "generate":
            inputs = self.processor(text=prompt, return_tensors="pt").to(self.device)
            n = int(inputs["input_ids"].shape[-1])
            with torch.inference_mode():
                output = self.model.generate(
                    **inputs, max_new_tokens=req["max_new_tokens"], do_sample=False
                )
            generated = output[0, n:]
            return {
                "text": self.processor.tokenizer.decode(generated, skip_special_tokens=True),
                "input_tokens": n, "output_tokens": int(generated.shape[0]),
            }

        inputs = self.processor(text=prompt, images=images or None, return_tensors="pt",
                                images_kwargs={"max_soft_tokens": req["soft_tokens"]})
        inputs = {k: v.to(self.device) if hasattr(v, "to") else v for k, v in inputs.items()}
        with torch.inference_mode():
            out = self.model(**inputs, logits_to_keep=1, use_cache=False)
        logits = out.logits[0, -1, :].float()
        ids = self.letters[:req["count"]].to(logits.device)
        return {
            "logits": logits.index_select(0, ids).tolist(),
            "log_z": float(torch.logsumexp(logits, dim=-1).item()),
            "input_tokens": int(inputs["input_ids"].shape[-1]),
        }

    def transcribe(self, audio, prompt, language):
        if self.whisper is None:
            from transformers import pipeline

            try:
                from huggingface_hub import snapshot_download
                source = snapshot_download(self.asr_name, local_files_only=True)
            except Exception:
                source = self.asr_name
            opts = dict(device=self.device, dtype=(self.torch.float16 if self.device.type == "cuda"
                                                   else self.torch.float32))
            try:
                self.whisper = pipeline("automatic-speech-recognition", model=source, **opts)
            except Exception:
                if source == self.asr_name:
                    raise
                self.whisper = pipeline("automatic-speech-recognition", model=self.asr_name, **opts)
            _encoder_without_maps(self.whisper.model)
        args = {"task": "transcribe"}
        if language:
            args["language"] = language
        if prompt:
            args["prompt_ids"] = self.whisper.tokenizer.get_prompt_ids(
                prompt, return_tensors="pt").to(self.device)
        try:
            result = self.whisper(
                {"raw": audio, "sampling_rate": 16000},
                chunk_length_s=30, stride_length_s=5, batch_size=1,
                return_timestamps="word", generate_kwargs=args, ignore_warning=True,
            )
            return {"chunks": result.get("chunks", [])}
        finally:
            if self.device.type == "cuda":
                self.torch.cuda.empty_cache()


def main():
    source = sys.stdin.buffer
    output, sys.stdout = sys.stdout, sys.stderr
    models = Models(json.loads(source.readline()))
    print('{"ready":true}', file=output, flush=True)
    for line in source:
        try:
            response = models.infer(json.loads(line), source)
            encoded = json.dumps(response, allow_nan=False,
                                 default=lambda value: value.item())
        except Exception as exc:
            encoded = json.dumps({"error": type(exc).__name__})
        print(encoded, file=output, flush=True)


if __name__ == "__main__":
    main()
