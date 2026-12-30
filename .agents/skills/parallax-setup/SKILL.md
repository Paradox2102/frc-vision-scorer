---
name: parallax-setup
description: Install or repair Parallax for FRC vision scouting and verify the selected GPU, runtime, model weights and reader.
---

When setup requires choosing GPU compute, automatically run `./parallax dev gpu inference --json` from the configured scorer checkout first. Substitute `evaluation` or `training` for those workloads. Follow GPU selection in AGENTS.md and honor the selected host.

Work at the repo root on the machine doing inference. Use the relevant hardware section of docs/installation.md. For SSH, launcher/README.md explains the two private forwards.

1. Inspect `./parallax config` and `./parallax install --dry-run`. Keep the existing native or Docker choice. Confirm GPU, memory and missing LFS files. The CPU profile cannot run SAM 3.
2. Use `./parallax setup --keys` interactively for missing credentials. Keep key values out of chat and commands. Check TBA, gated facebook/sam3 and, on local NVIDIA, Gemma access. AMD and Apple require explicit hosted reader selection for judge calls.
3. Run `./parallax install` using the chosen runtime. The launcher selects Torch wheels, SAM pins and the judge environment. Reserve `--repair` for an intentional reinstall.
4. Run `./parallax doctor --models`. Report which inference checks actually passed and the first blocker. For missing SAM weights check the cache in the runtime doing inference. For individual model failures see docs/development.md under Troubleshooting.
