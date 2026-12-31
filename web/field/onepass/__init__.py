"""One pass over a recording: small models in batches, then the whole-match solve. No live tracker."""

import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # on a Mac: do on the processor what Metal cannot. Read when torch is loaded
