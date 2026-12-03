#!/usr/bin/env python3
"""Production local & pod HTTP server for the fine-tuned Gemma 4 E4B FRC Judge.

Speaks TypeSafe Jev's exact ``POST /v1/systemone`` wire schema (plus ``GET /healthz``)
so ``web/jev_reader.py`` routes bumper reads, 2-image lineup matching, tag checks,
and replay audits here transparently when ``JEV_URL=http://127.0.0.1:8105/v1/systemone``.

Runs inside the isolated ``.venv-gemma4`` environment (which holds ``transformers>=5.5``
for Gemma 4 without colliding with the app venv's SAM3/YOLO pins):

    .venv-gemma4/bin/python -m web.frc_judge.server --port 8105
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import sys
import tarfile
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from web.frc_judge.prompt import (  # noqa: E402
    build_choice_messages,
    pick_max_soft_tokens,
    resolve_letter_token_ids,
)

DEFAULT_MODEL = "google/gemma-4-E4B-it"
DEFAULT_ADAPTER_CANDIDATES = (
    "data/teacher/models/frc_judge_e4b_v3.tar",
    "checkpoints/frc_judge_e4b_v3_polish/last",
)


def resolve_adapter_dir(adapter_spec: Optional[str]) -> Optional[Path]:
    """Resolve an adapter directory or packed ``.tar`` bundle to a PEFT directory.

    When ``adapter_spec`` is a ``.tar`` archive (e.g. shipped to RunPod/Vast pods
    as ``data/teacher/models/frc_judge_e4b_v3.tar``), extracts ``adapter_config.json``
    and ``adapter_model.safetensors`` atomically into a sibling directory once.
    """
    candidates: list[Path] = []
    if adapter_spec:
        p = Path(adapter_spec)
        candidates.append(p if p.is_absolute() else (REPO / p))
    else:
        for rel in DEFAULT_ADAPTER_CANDIDATES:
            candidates.append(REPO / rel)

    chosen: Optional[Path] = None
    for c in candidates:
        if c.exists():
            chosen = c
            break
    if chosen is None:
        if adapter_spec:
            raise FileNotFoundError(f"FRC Judge adapter not found: {adapter_spec}")
        return None

    if chosen.is_dir():
        return chosen

    if chosen.is_file() and chosen.suffix == ".tar":
        dest = chosen.with_suffix("")
        stamp = dest / ".tar_mtime"
        want = f"{chosen.stat().st_size}:{int(chosen.stat().st_mtime)}"
        if (dest / "adapter_config.json").is_file() and (dest / "adapter_model.safetensors").is_file():
            if stamp.is_file() and stamp.read_text().strip() == want:
                return dest
        tmp = dest.with_name(dest.name + f".tmp.{os.getpid()}")
        tmp.mkdir(parents=True, exist_ok=True)
        with tarfile.open(chosen, "r:*") as tf:
            for m in tf.getmembers():
                if not m.isfile():
                    continue
                base = Path(m.name).name
                if base not in ("adapter_config.json", "adapter_model.safetensors"):
                    continue
                src = tf.extractfile(m)
                if src is not None:
                    (tmp / base).write_bytes(src.read())
        if not (tmp / "adapter_config.json").is_file() or not (tmp / "adapter_model.safetensors").is_file():
            raise ValueError(f"adapter archive {chosen} missing adapter_config.json / adapter_model.safetensors")
        (tmp / ".tar_mtime").write_text(want + "\n")
        if dest.exists():
            import shutil
            shutil.rmtree(dest, ignore_errors=True)
        os.replace(tmp, dest)
        return dest

    raise ValueError(f"unsupported adapter path (expected dir or .tar): {chosen}")


def normalise_answers(answers: dict, questions: dict) -> dict:
    """Fill choice/confidence, renormalise, and check every option is present."""
    out = {}
    for qid, q in questions.items():
        a = answers.get(qid)
        if a is None:
            raise ValueError(f"backend returned no answer for question {qid!r}")
        probs = {str(k): float(v) for k, v in a["probabilities"].items()}
        missing = set(q.get("criteria", {})) - set(probs)
        if missing:
            raise ValueError(f"{qid}: backend probabilities miss options {sorted(missing)}")
        tot = sum(probs.values())
        if tot <= 0:
            raise ValueError(f"{qid}: probabilities sum to {tot}")
        probs = {k: v / tot for k, v in probs.items()}
        top = max(probs, key=probs.get)
        out[qid] = {
            "type": q.get("type", "choice"),
            "choice": top,
            "probabilities": probs,
            "confidence": probs[top],
            **{k: v for k, v in a.items() if k != "probabilities"},
        }
        if q.get("type") == "noul" and "true" in probs:
            out[qid]["noul"] = probs["true"]
    return out


class Gemma4JudgeBackend:
    """Single-forward-pass (``logits_to_keep=1``) Gemma 4 E4B choice model."""

    def __init__(
        self,
        *,
        model: str = DEFAULT_MODEL,
        adapter: Optional[str] = None,
        device: str = "cuda",
        max_soft_tokens: int = 280,
        load_in_4bit: bool = False,
        temperature: float = 1.0,
    ) -> None:
        import torch
        from transformers import AutoModelForMultimodalLM, AutoProcessor

        try:
            from dotenv import load_dotenv
            load_dotenv(REPO / ".env")
        except Exception:
            pass

        self.torch = torch
        self.device = torch.device(device)
        self.default_soft_tokens = int(max_soft_tokens)
        self.temperature = float(temperature)
        adapter_dir = resolve_adapter_dir(adapter)

        base_name = Path(model).name if Path(model).exists() else model.rstrip("/").split("/")[-1]
        self.name = f"{base_name}+{adapter_dir.name}".lower() if adapter_dir else base_name.lower()

        token = os.environ.get("HF_TOKEN") or None
        is_local = Path(model).exists()
        try:
            self.processor = AutoProcessor.from_pretrained(model, local_files_only=True)
            local_only = True
        except Exception:
            self.processor = AutoProcessor.from_pretrained(model, token=token)
            local_only = is_local

        load_kwargs = {"dtype": torch.bfloat16, "local_files_only": local_only}
        if not local_only and token:
            load_kwargs["token"] = token
        if load_in_4bit:
            from transformers import BitsAndBytesConfig
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
            load_kwargs["device_map"] = {"": self.device.index or 0}
        else:
            load_kwargs["device_map"] = {"": str(self.device)}

        self.model = AutoModelForMultimodalLM.from_pretrained(model, **load_kwargs)
        if adapter_dir is not None:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, str(adapter_dir))
            if not load_in_4bit:
                self.model = self.model.merge_and_unload()
        self.model.eval()
        self.letter_ids = resolve_letter_token_ids(self.processor.tokenizer)

        if device.startswith("cuda") and torch.cuda.is_available():
            alloc = torch.cuda.memory_allocated() / 2**30
            print(
                f"[frc_judge] loaded {self.name} (adapter={adapter_dir}, "
                f"soft_tokens={self.default_soft_tokens}, 4bit={load_in_4bit}) "
                f"GPU alloc: {alloc:.2f} GiB",
                flush=True,
            )

    def _score_question(self, state, images, question) -> tuple[dict, int]:
        torch = self.torch
        messages, option_ids, option_letters = build_choice_messages(state, images, question)
        soft_tokens = pick_max_soft_tokens(images, self.default_soft_tokens)

        prompt_text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        img_list = list(images.values()) if images else None
        inputs = self.processor(
            text=prompt_text,
            images=img_list,
            return_tensors="pt",
            images_kwargs={"max_soft_tokens": soft_tokens},
        )
        inputs = {k: v.to(self.device) if hasattr(v, "to") else v for k, v in inputs.items()}
        n_tokens = int(inputs["input_ids"].shape[-1])

        with torch.inference_mode():
            out = self.model(**inputs, logits_to_keep=1, use_cache=False)
        last_logits = out.logits[0, -1, :].float()

        opt_tid = torch.tensor(
            [self.letter_ids[ltr] for ltr in option_letters],
            device=last_logits.device,
            dtype=torch.long,
        )
        opt_logits = last_logits.index_select(0, opt_tid)
        probs = torch.softmax(opt_logits / max(self.temperature, 1e-4), dim=-1).tolist()

        log_z = torch.logsumexp(last_logits, dim=-1)
        letter_mass = float(torch.exp(torch.logsumexp(opt_logits, dim=-1) - log_z).item())
        return {"probabilities": dict(zip(option_ids, probs)), "letter_mass": round(letter_mass, 4)}, n_tokens

    def answer(self, state, images, questions) -> dict:
        answers = {}
        total_tokens = 0
        for qid, q in questions.items():
            ans, n_tok = self._score_question(state, images, q)
            answers[qid] = ans
            total_tokens += n_tok
        return {"answers": answers, "input_tokens": total_tokens}


def make_handler(backend, lock: threading.Lock):
    from PIL import Image

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):
            pass

        def _send(self, code: int, body: dict):
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path.rstrip("/") in ("/healthz", "/health"):
                self._send(200, {"ok": True, "model": backend.name})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            if self.path.rstrip("/") != "/v1/systemone":
                self._send(404, {"error": "not found"})
                return
            try:
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                images = {}
                for ref, asset in (req.get("assets") or {}).items():
                    if asset.get("type") != "image":
                        raise ValueError(f"asset {ref!r}: only images are supported")
                    raw = base64.b64decode(asset["data_base64"])
                    images[ref] = Image.open(io.BytesIO(raw)).convert("RGB")
                questions = req["questions"]
                t0 = time.perf_counter()
                with lock:
                    res = backend.answer(req.get("state"), images, questions)
                dt = time.perf_counter() - t0
                body = {
                    "model": backend.name,
                    "answers": normalise_answers(res["answers"], questions),
                    "usage": {"input_tokens": res.get("input_tokens"), "output_tokens": 0},
                    "timing": {"model_s": round(dt, 4)},
                }
                self._send(200, body)
            except Exception as e:
                traceback.print_exc()
                self._send(500, {"error": f"{type(e).__name__}: {e}"})

    return Handler


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=os.environ.get("FRC_JUDGE_MODEL", DEFAULT_MODEL))
    ap.add_argument("--adapter", default=os.environ.get("FRC_JUDGE_ADAPTER") or None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=int(os.environ.get("FRC_JUDGE_PORT", "8105")))
    ap.add_argument("--max-soft-tokens", type=int, default=280)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--load-in-4bit", "--4bit", dest="load_in_4bit", action="store_true",
                    default=os.environ.get("FRC_JUDGE_4BIT", "0") in ("1", "true", "yes"))
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    backend = Gemma4JudgeBackend(
        model=args.model,
        adapter=args.adapter,
        device=args.device,
        max_soft_tokens=args.max_soft_tokens,
        load_in_4bit=args.load_in_4bit,
        temperature=args.temperature,
    )
    dt = time.perf_counter() - t0
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(backend, threading.Lock()))
    print(
        f"[frc_judge] ready ({backend.name}) in {dt:.1f}s; "
        f"serving http://{args.host}:{args.port}/v1/systemone",
        flush=True,
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
