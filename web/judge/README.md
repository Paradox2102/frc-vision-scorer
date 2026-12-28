# Native local judge

`web/host/build.sh` builds `.parallax-dev/blood/judge`. The scorer starts it
through `web/start_judge.sh` when needed. Use `web/stop_judge.sh` for an
instance launched by this checkout. Both scripts use a checkout and port
specific lock and validate process ownership on Linux. `FRC_JUDGE_PID` and
`FRC_JUDGE_LOG` can override the default file locations.

The Blood server listens on 127.0.0.1 by default and implements `/health`,
`/healthz`, `/v1/systemone`, `/v1/generate` and `/v1/transcribe`. Generation
and transcription require a JSON content type and a loopback Host header or
an explicitly configured host in `FRC_JUDGE_ALLOWED_HOSTS`. Transcription
allows local file protocols only. Keep the server private.

Blood unpacks adapter archives, formats the ordered choice prompts, decodes
images and audio, normalizes logits and repairs missing word times. A single
long-lived `web.frc_judge.worker` process holds the Gemma and Whisper models.
Its pipe protocol carries a JSON header followed by raw BGR images or 16 kHz
mono signed 16-bit PCM. It returns model logits, generated text or timestamped
chunks. Set `FRC_JUDGE_PYTHON` or `FRC_JUDGE_VENV` for the model interpreter.
`PARALLAX_MODEL_ROOT` selects the local adapter and default virtual environment.

Run `blood test judge --engine native` from `web`. The archive test needs
tar. Unit tests use no model weights or remote services.
