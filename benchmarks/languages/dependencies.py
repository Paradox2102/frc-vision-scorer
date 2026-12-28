"""Count static Python dependency references under web/ at an exact Git revision.

A reference line counts once per group. A whole-function count merges overlapping
spans so that nested functions do not inflate it. Never infer portability from
an import alone. Neither dependencies called through attributes on objects nor
dynamically loaded modules are reliably identifiable from a syntax tree.
"""

import argparse
import ast
import io
import json
import subprocess
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GROUPS = {
    "models": "torch torchvision sam2 sam3 ultralytics huggingface_hub transformers timm triton peft qwen_vl_utils easyocr pytesseract anthropic supervision".split(),
    "imaging": "cv2 PIL av pupil_apriltags".split(),
    "array": "numpy scipy".split(),
    "server": "fastapi starlette uvicorn aiosqlite sqlite3 httpx requests websockets yt_dlp".split(),
}
FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)


def count(src):
    tree = ast.parse(src)
    aliases = {}
    owners = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            owners[child] = node
    lines = set(range(1, len(src.splitlines()) + 1))
    result = {"lines": len(lines)}
    for name, modules in GROUPS.items():
        refs, body = set(), set()
        aliases.clear()
        for item in ast.walk(tree):
            if isinstance(item, ast.Import):
                for a in item.names:
                    root = a.name.partition(".")[0]
                    if root in modules:
                        aliases[a.asname or root] = root
                        refs.add(item.lineno)
            if (
                isinstance(item, ast.ImportFrom)
                and not item.level
                and item.module
                and item.module.partition(".")[0] in modules
            ):
                for a in item.names:
                    aliases[a.asname or a.name] = item.module
                    refs.add(item.lineno)
        if aliases:
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Name)
                    and isinstance(node.ctx, ast.Load)
                    and node.id in aliases
                ):
                    refs.add(node.lineno)
                    parent = node
                    while parent in owners and not isinstance(parent, FUNCTIONS):
                        parent = owners[parent]
                    if isinstance(parent, FUNCTIONS):
                        body.update(range(parent.lineno, parent.end_lineno + 1))
        result[name] = len(refs)
        result[name + "_scope"] = len(body | refs)
    return result


def audit(ref):
    archive = subprocess.check_output(["git", "archive", ref, "--", "web"], cwd=ROOT)
    with tarfile.open(fileobj=io.BytesIO(archive)) as src:
        files = {
            entry.name: count(src.extractfile(entry).read().decode("utf8"))
            for entry in src
            if entry.isfile() and entry.name.endswith(".py")
        }
    return {
        "revision": ref,
        "files": len(files),
        "totals": {
            k: sum(f[k] for f in files.values()) for k in next(iter(files.values()))
        },
        "files_referencing": {
            k: sum(bool(f[k]) for f in files.values()) for k in GROUPS
        },
        "by_file": files,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("revision", nargs="?", default="HEAD")
    parser.add_argument("--files", action="store_true")
    args = parser.parse_args()
    report = audit(args.revision)
    if not args.files:
        del report["by_file"]
    print(json.dumps(report, indent=2))
