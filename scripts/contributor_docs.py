"""Generate the registry reference and synchronized, portable Claude skill files."""

import argparse
from pathlib import Path

from web.job_config import KNOBS

ROOT = Path(__file__).resolve().parents[1]
SKILLS = ("setup", "run", "benchmark", "evaluate", "debug", "experiment")


def settings():
    lines = [
        "# Job settings",
        "",
        "Generated from [the Blood registry](../web/domain/settings.blood) through [the Python adapter](../web/job_config.py) by `python -m scripts.contributor_docs`. Search for the JSON key or environment variable.",
        "",
        "A job takes its settings from per-job JSON, runtime settings, the environment and finally the code defaults below, in that order. The launcher sets environment values. Inspect `GET /api/settings` for the next job's effective values and sources.",
        "",
        "Status describes the control, independent of whether it starts enabled. Supported covers normal use. Experimental needs validation for your workload. Legacy serves older backends. Deprecated preserves past experiments with poor results. See [the evidence](experiments.md). Older aliases remain accepted. The canonical name wins.",
        "",
    ]
    for section in dict.fromkeys(k.section for k in KNOBS):
        lines.extend(
            [
                f"## {section}",
                "",
                "| JSON key | Environment | Type | Default | Choices or bounds | Status | Older aliases |",
                "|---|---|---|---|---|---|---|",
            ]
        )
        for k in KNOBS:
            if k.section != section:
                continue
            bounds = ", ".join(str(v) for v in k.choices or ())
            if k.min is not None or k.max is not None:
                bounds = ", ".join(
                    f"{sign} {v}"
                    for sign, v in (("≥", k.min), ("≤", k.max))
                    if v is not None
                )
            aliases = ", ".join(f"`{a}`" for a in (*k.aliases, *k.env_aliases))
            default = str(k.default).lower() if k.type is bool else str(k.default)
            lines.append(
                f"| `{k.name}` | `{k.env}` | {k.type.__name__} | `{default}` | {bounds or '—'} | {k.status} | {aliases or '—'} |"
            )
        lines.append("")
    return "\n".join(lines)


def outputs():
    yield ROOT / "docs/settings.md", settings()
    for skill in SKILLS:
        path = Path("skills") / f"parallax-{skill}" / "SKILL.md"
        text = (ROOT / ".agents" / path).read_text()
        if (
            not text.startswith(f"---\nname: parallax-{skill}\ndescription: ")
            or "\n---\n" not in text
        ):
            raise ValueError(f"Invalid skill metadata in {path}")
        yield ROOT / ".claude" / path, text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for path, text in outputs():
        if path.is_file() and path.read_text() == text:
            continue
        if args.check:
            raise SystemExit(
                f"Stale or missing {path.relative_to(ROOT)}. Run python -m scripts.contributor_docs"
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


if __name__ == "__main__":
    main()
