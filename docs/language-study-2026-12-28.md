# Where Blood and Rust could help Parallax

28 December 2026 · Base `fb85ce493` · [How to run the experiments](../benchmarks/languages/README.md)

> This was the initial two-function study. The [integrated Blood follow-up](blood-pipeline.md) runs the full Curie QM8 pipeline and compares the replays.

**Keep the scorer in Python.** Make the job lifecycle and data contracts easier to review first. Blood is worth a separate experiment in controlling what AI-written code can do. Rust is the stronger candidate for shipping a native Python extension if a measured bottleneck justifies distributing one. Neither prototype changes the running scorer.

## What an agent needs to know

At the base revision, [web/app.py](../web/app.py) contains 19,831 lines and 92 route decorators. `InferenceJob` has 229 methods. Its [process_video](../web/app.py#L11126) method alone spans 3,076 lines. A contributor can read the bumper scheduling rule and still miss where a crop got its timestamp, whether the assigned slot has changed occupants, or whether final labels are ready.

Two historical bugs illustrate what to change.

- **Which frame?** [The read clock regression](../tests/test_vlm_read_clock.py) mixed a processed-frame count with source-video timestamps. [The crop stamp regression](../tests/test_vlm_read_frame_stamp.py) involved a background result arriving after a slot changed. Give source frames, sample indices, slots and team numbers distinct types. Pass the crop's frame and identity together. Use a static checker on the extracted modules and tests that delay a read across reassignment.
- **Which completion?** The scorer records [processing time](../web/app.py#L13783) before [final labelling](../web/app.py#L14034). A client relying on the first completion signal can consume an unfinished result. Extract a small finalization state machine. Test pending labels, intentional disablement, success, failure and cancellation. Share the acceptance rule in [launcher/dev.py](../launcher/dev.py#L291) across result consumers. Keep the reason for any degraded result.

Start with one typed Python module and a small adapter in the job. Keep the [models](../web/field/sam3_tracker.py), video decoding, NumPy and SciPy calls behind explicit inputs. Preserve the [code map](code-map.md), generated settings and [CPU regression suite](testing.md) as fast feedback for agents. A wholesale port would have to reproduce model loading, device quirks, settings precedence, saved formats and cancellation behavior at the same time.

## What a compiler caught

We tried two deliberate edits to the same [bumper retry rule](../web/field/identity_confidence.py#L149) in disposable copies.

| Edit | Blood 0.0.25 | Rust 1.95.0 |
|---|---|---|
| Read a settings file inside the policy | `blood check --json` pinpointed the missing filesystem service | A standard-library file read compiled without a signature change |
| Change the exact audit deadline from `>=` to `>` | Compiled. The deadline test and the Python comparison failed. | Compiled. The same two checks failed. |

Blood's [explicit services and failures](https://github.com/anomalyco/blood/blob/dev/docs/guide/effects.md) give a reviewer a useful signal. A rule expected to depend only on supplied data now asks for a filesystem. An agent can still edit the declaration, so review changes to the services themselves. Its [agent tooling](https://github.com/anomalyco/blood/blob/dev/skills/blood/SKILL.md) provided a caller list, structured diagnostics, a command to rerun a failure and cached results for unchanged tests. The caller list stops at the native boundary. The Python callers and tests still need separate checks.

Rust offers [exhaustive matches](https://doc.rust-lang.org/book/ch06-02-match.html) for result states and [checks on transferring and sharing data between threads](https://doc.rust-lang.org/book/ch16-04-extensible-concurrency-sync-and-send.html). Those checks apply within Rust. In our prototype the adapter still has to guarantee that Python buffers are aligned, live and exclusive where required. A shipping version could use [PyO3](https://pyo3.rs/main/) and [maturin](https://www.maturin.rs/distribution.html) with a wheel build matrix and a Python fallback.

The [Blood project](https://github.com/anomalyco/blood) describes early pre-alpha software, gaps in the ownership checker and experimental Windows support. Its [release notes](https://github.com/anomalyco/blood/releases/tag/v0.0.25) explicitly disclaim compatibility before 1.0. Its [C interface](https://github.com/anomalyco/blood/blob/dev/docs/guide/ffi.md) worked on Linux. Volunteer installations on other platforms, library upgrades and compatibility with existing Python model packages remain real maintenance costs. The tests below measure specific behavior. They cannot establish which language makes agents more productive.

## What ran faster

Both branches tested the same Python code on Linux x86-64, Ryzen 5 7600X, Python 3.12.3 and NumPy 2.3.5. We used C-compatible libraries through `ctypes` for both. Each implementation matched 93,312 generated policy decisions across all seven outcomes and 44 synthetic six-team path cases, including every selected node and score.

| Work handed to the library | Python reference | Blood | Rust |
|---|---:|---:|---:|
| One decision, median of 8 sweeps | 0.232–0.234 µs | 1.687 µs | 1.553 µs |
| One path pass, median of 20 runs | 9.32–9.39 ms | 1.15 ms | 1.10 ms |

Each branch measured its own Python reference. Rebuilding a native argument record and a Python result for every tiny decision costs more than running this rule in Python. In contrast, [best_paths](../web/field/hindsight/whole_match.py#L193) can take an entire graph in one call. The generated case had 600 frames, 2,950 detections and 217,808 edge costs. The native implementations fuse arithmetic and comparisons that the NumPy version performs in multiple steps. A different Python implementation, binding or batch size could change the result.

### How much that saved on broadcasts

We ran the [offline solver](../web/field/hindsight/whole_match.py#L258) on the four stock broadcast traces from the [December path study](whole-match-2026-12-20.md). Each input used its recorded machine labels, fused detections and six-team roster, without added S4 vectors or projected panel reads. Each native library replaced only the forward pass, in memory. Python still built the graph, resolved conflicts and assembled paths.

Each cell is the median time in seconds across four timed solves after one warmup, alternating order. The paired Python runs show the variation between sessions.

| Recording | Passes | Python with Blood trial | Blood | Python with Rust trial | Rust |
|---|---:|---:|---:|---:|---:|
| 2025 Hopper QM2 | 31 | 1.660 | 0.950 | 1.644 | 0.952 |
| San Diego QM14 | 24 | 1.278 | 0.780 | 1.256 | 0.782 |
| Curie QM8 | 51 | 2.148 | 1.228 | 2.163 | 1.242 |
| 2026 Hopper QM45 | 97 | 3.829 | 2.232 | 3.769 | 2.223 |

**Each native version returned the same complete solver result and pass count as Python on every run.** Solver time fell by 38–43%, saving 0.47–1.60 seconds per recording. The small differences between native versions give little reason to prefer one for speed. Equality preserves any mistakes in the reference. This comparison does not measure identification accuracy or rerun video inference.

The scale matters. In the separate [one-minute camera trial](../benchmarks/RESULTS.md#one-minute-camera-test) on an RTX PRO 6000 with one worker, SAM tracking took 78.69 seconds and final labels arrived at 160.8 seconds. Moving a path function cannot remove that tracking work. The archived solver runs and camera trial cover different jobs. Their times cannot be combined to estimate a full-scorer speedup.

## What to do next

1. **Refactor the Python boundary first.** Extract immutable inputs, explicit outcomes and one side-effecting adapter for finalization. Use the existing [regression cases](testing.md) and hand-labelled matches as independent checks. Keep the Python path as a reference for any native implementation.
2. **Evaluate Blood on agent maintenance.** Give the same agent, model version, context and budget fresh copies of equivalent modules. Require each to add an audit reason, keep immediate requests ahead of backoff and handle late reads after a slot change. Hide the edge-case tests, rotate language order and repeat. Track first-pass success, hidden regressions, edits outside the module, time, tokens and reviewer fixes. Include a version upgrade. An advantage on repeated changes would justify a larger offline experiment.
3. **Use Rust selectively for compute.** If repeated offline reprocessing becomes a bottleneck, time the entire target workload, including data movement, start-up and packaging. Compare the native path against simplifying the Python algorithm. For an integrated scorer trial, record time to final labels, throughput, peak memory, correct names, wrong names and coverage on the same recordings and configuration. Preserve the Python fallback, test each supported platform and reject changes that silently alter ties or assignments.

The two branches are research artifacts. Their native toolchains are optional. The normal CPU test suite does not build these libraries, so run the [comparison drivers](../benchmarks/languages/README.md) separately when editing them.
