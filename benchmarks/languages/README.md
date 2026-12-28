# Compare a native implementation with Parallax

These experiments run outside the scorer. Each branch provides the same Python drivers and one implementation. Run from that worktree's root on Linux x86-64 in the [CPU test environment](../../docs/testing.md). The original Python functions supply the expected output. Use a library you built from the corresponding branch.

## Build the library on your branch

### Blood

Use [Blood 0.0.25](https://github.com/anomalyco/blood/releases/tag/v0.0.25) and Clang 16 or newer. The package pins the version. The compiler can show who calls a function and which services it needs.

```bash
set -e
out="$PWD/.parallax-dev/languages"
mkdir -p "$out"
lib="$out/blood.so"
(
  cd benchmarks/languages/blood
  blood test
  blood check
  blood lint
  blood show bumper.decide --callers
  blood build bumper --emit cdylib --emit-header "$out/blood.h" -o "$lib"
)
```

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
