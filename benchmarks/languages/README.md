# Compare a native implementation with Parallax

> **Historical experiment.** These measurements and commands describe the revisions named here. For the native server, current model boundary and verification, see the [Blood runtime guide](../../docs/blood-native.md).

This branch runs the [integrated Blood scorer](../../docs/blood-pipeline.md). These separate comparison drivers import reference functions from Git revision `fb85ce493`. Run them from a checkout containing that revision on Linux x86-64 in the [CPU test environment](../../docs/testing.md). The Rust prototype lives in its own worktree.

## Build the library on your branch

### Blood

Use [Blood 0.0.25](https://github.com/anomalyco/blood/releases/tag/v0.0.25) with Clang 18. The packages pin the compiler version.

```bash
set -e
bash web/blood/build.sh
lib="$PWD/.parallax-dev/blood/scorer.so"
(cd web/blood && blood show scorer.decide --callers)
python -m benchmarks.languages.parity
python -m benchmarks.languages.domain --time
python -m benchmarks.languages.dependencies HEAD --files
```

The domain comparison exercises match reports, live scoring, zones and constrained paths. Its optional timing covers only score attribution. The [dependency inventory](../../docs/blood-migration.md) counts overlapping library references in committed source.

The parity check exercises the complete optimizer on 40 problems, 100 volley extractions and 100 smoother inputs. The [full-match instructions](../../docs/blood-pipeline.md#compare-two-runs) explain how to compare complete GPU jobs and run six scouting metrics on the same saved inputs.

### Rust

Tested with Rust 1.95.0. The experiment uses the standard library and no external crates.

```bash
set -e
out="$PWD/.parallax-dev/languages"
mkdir -p "$out"
lib="$out/rust.so"
src=benchmarks/languages/rust/lib.rs
rustc --edition=2024 -Dwarnings --test "$src" -o "$out/rust-tests"
"$out/rust-tests"
rustc --edition=2024 -Dwarnings --crate-type cdylib -O "$src" -o "$lib"
```

## Compare the outputs and time the calls

In the same shell, use the library built above.

```bash
python -m benchmarks.languages.compare "$lib" --time
python -m benchmarks.languages.paths "$lib" --time
```

- The first driver compares due status, reason, priority (absolute tolerance 1e-12) and audit flag against [decide_vlm_read](../../web/field/identity_confidence.py). It crosses two interval settings, novelty on and off, flag combinations, team counts, confidence boundaries and times before, at and after deadlines. It covers all seven outcomes. The input grid stresses boundaries and has no intended match frequency distribution.
- The second compares the Boolean path membership and every floating-point score to [best_paths](../../web/field/hindsight/whole_match.py) with exact array equality. It uses six teams, finite rewards or negative infinity and finite motion costs or positive infinity. The 44 cases include empty frames, a gap longer than the motion window, tied paths and unreachable teams. The timed case uses seed 2102 at 10 Hz for 600 frames.
- Both drivers warm up during correctness checks and alternate execution order. Times include Python argument packing and result conversion. The path timer also includes flattening edge arrays and allocating outputs. It excludes building the common graph. The foreign interface depends on matching layouts, lengths, alignment and array lifetimes. Blood exports can signal a trap with a zero return, so the drivers check the thread's trap code immediately after each call.

## Optional comparison with private traces

For a [saved extended trace](../../docs/whole-match-2026-12-20.md#reproduce), pass a directory containing one `<match_key>.json` panel packet per match, followed by one or more run directories. Each run needs `job.json`, `input.json`, `meta.json` and `trace.json`. Keep all inputs and outputs local.

```bash
python -m benchmarks.languages.replay "$lib" "$ROSTER_DIR" "$RUN_DIR"
```

Only the roster comes from the panel packet. The driver uses recorded machine labels and fused detections. It omits extra appearance vectors and projected panel reads. It checks job and label status, uses the source frame rate and temporarily replaces only `best_paths` inside the benchmark process. It compares the complete returned object and number of passes on every repetition, including warmup. Timings cover graph construction, path selection, conflict resolution and output assembly. Input loading, comparison, video processing and inference are outside the timer. It writes no replay. Run the two languages sequentially on the same host.

## Try two edits in a disposable copy

1. Inside the policy function, add a read of a settings file and compile. Try `let _ = std.sys.Fs.read_text("settings.json") ?? ""` in Blood or `let _ = std::fs::read_to_string("settings.json");` in Rust. Use `blood check --json` or `rustc --edition=2024 --crate-type cdylib --emit metadata` on the Rust library root. Blood reports the undeclared filesystem service. Standard Rust accepts the read. Undo the edit.
2. In the audit rule change `age >= q.audit` to `age > q.audit`. Both compile. The native deadline test and the Python comparison each detect the regression when run against the edited version. Restore the rule before timing.

See the [findings and limits](../../docs/language-study-2026-12-28.md).
