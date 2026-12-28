# Community hardware benchmarks

[Compare hardware](RESULTS.md) · [Cameras, jobs and analysis](CONCURRENCY.md) · [Install the launcher](../launcher/README.md) · [Report a result](https://github.com/Paradox2102/frc-vision-scorer/issues/new?template=benchmark.md)

The database is a reviewed directory of [JSON reports](results/). Each report pairs the detected hardware profile with the deployment method, release and raw timings. The launcher shows same-version medians for the selected profile and runtime, preferring the same GPU model and then the closest CPU count. **Compare hardware benchmarks** opens the offline table for all versions and the paired Curie trials. The launcher and this directory use the same reports and replay calculations. An example is a measurement on the named machine. It never overrides local settings.

## Measure your machine

Use an idle GPU. Run diagnostics first. Pick a new filename for each measurement. The commands leave launcher preferences and saved tuning untouched.

```bash
./parallax doctor --models
./parallax benchmark --presets --export my-machine-native.json
./parallax benchmark --presets --runtime docker --export my-machine-docker.json
```

On rentals add `--provider vast` or `--provider runpod`. The provider is a label and does not provision a machine. Use the [SSH setup](../launcher/README.md#ssh-and-headless-machines) on the GPU host. Use a private checkout, avoid copying your personal environment file, and remove the rental and its disk when finished. [Full-match tuning](../deploy/runpod/README.md#4-tune-pick-the-best-profile-that-fits-the-budget) measures a different workload.

For a short test without gated weights, run `./parallax benchmark --export my-machine.json`. This contributes component timings only. Use `./parallax benchmark --apply` separately to tune local loader and drawing settings.

## What is measured

The preset test runs real base SAM 3 on one synthetic 960 × 540 camera for 20 seconds of source time. It requires the checkpoint or approved Hugging Face access. Three moving boxes are prompted in frame zero. Speed, Balanced and Detail use 5, 10 and 15 frames per second, producing 100, 200 and 300 JPEGs. The runner uses 200-frame chunks, up to 16 loaders, a warm-up and three rounds with rotating order. Each timed call includes frame loading and propagation. Accelerator synchronization brackets the timer. A run fails if any frame lacks the expected three objects. The peak is allocated PyTorch memory, excluding other processes and driver reservations.

This isolates tracking speed. It excludes video generation, model startup, match detection, calibration, reading numbers, multi-camera concurrency and final replay rendering. Use [real match and batch measurements](../README.md#minimum-specs) to plan an event. A larger GPU can have a slower host CPU. Treat these as machine results and avoid extrapolating match duration from GPU memory.

The component test separately times the bumper detector, loading 16 JPEGs and drawing 12 HUD frames. It checks equal serial and parallel outputs. See [how suggestions work](../launcher/README.md#benchmark-and-tuning). The initial December 18 runs used the same test modules on the checkout based on `f7e6bb9f6`, with the preset harness added. Native cloud rows ran in the provider's Linux environment. The local Docker row used the NVIDIA image and explicit host device and library mounts. The local desktop was active during testing. The first MI350 native test covered components only. The native retest and Docker run include all presets with OpenCV mask cleanup enabled. See [AMD and ARM64 results](../docs/testing.md#amd-and-arm64).

## Contribute

1. Inspect the exported file. It contains GPU, CPU, driver, system, memory, runtime and benchmark information. Omit anything you do not want to share by keeping the report private. No automatic upload occurs.
2. Paste the reviewed JSON into a [benchmark issue](https://github.com/Paradox2102/frc-vision-scorer/issues/new?template=benchmark.md), or add it to `benchmarks/results/` in a pull request with a unique lowercase filename such as `2026-12-18-3090-native.json`. Keep raw samples unchanged.
3. For pull requests, run `./parallax benchmarks` and `./parallax benchmarks --check` from the project root and include the updated table. The Blood launcher validates and renders the table. CI validates fields and the generated table. Maintainers should check provenance and comparability before merging. No report can set launcher configuration.
