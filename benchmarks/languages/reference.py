"""Import the unmodified policy and path solver solely as comparison oracles."""

import subprocess
import sys
from functools import cache
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from tempfile import TemporaryDirectory

BASELINE = "fb85ce493a712999039c6c11585efbc4f33d58a0"
ROOT = Path(__file__).resolve().parents[2]


@cache
def original(module):
    """Use the pinned revision, even when main or this checkout has changed."""
    if module not in {
        "identity_confidence",
        "hindsight.whole_match",
        "fuel_launch",
        "smoother",
        "window_labels",
    }:
        raise ValueError("Unknown reference module")
    path = "web/field/" + module.replace(".", "/") + ".py"
    src = subprocess.check_output(["git", "show", f"{BASELINE}:{path}"], cwd=ROOT)
    name = "web.field." + module + "_baseline"
    with TemporaryDirectory() as folder:
        temp = Path(folder) / Path(path).name
        temp.write_bytes(src)
        spec = spec_from_file_location(name, temp)
        reference = module_from_spec(spec)
        sys.modules[name] = reference
        spec.loader.exec_module(reference)
    return reference
