# Headless batch experiments

Use Linux or macOS with the [installed package](../CONTRIBUTING.md).
Run from the repository root and choose a new output directory every time.
This matrix runs eight trials in order, one process at a time.

```sh
python -m robocell_lite.batch run runs/demo examples/*.yaml \
  --controller wait --controller advance:0.5 --seed 284 --seed 871
python -m robocell_lite.batch replay runs/recheck runs/demo/0003/manifest.json
```

Repeat `--controller` for each policy or configuration. `wait` holds position.
`advance:SPEED` requests a signed speed in m/s, subject to the scenario limits.
The defaults are `wait` and the seed in each scenario. The CLI accepts only
these built-in policies. Use the [Python interface](../README.md#python-interface)
to run other controllers.

To smoke test all YAML benchmark scenarios after installing the suite, run

```sh
python -m robocell_lite.batch run runs/smoke scenarios/*.yaml --controller wait --controller advance:0.5 --seed 284
```

## Inspect and repeat a failure

Read `summary.csv` for one row per scenario, controller and seed combination.
The `trial` column names the numbered directory. For a row with verdict
`fail`, substitute its directory for `0003` in the replay command above.
Keep these files together.

- `manifest.json` holds the same results, controller settings, seed, Python
  version, platform and shared simulator and reference controller revision.
  The revision is Git HEAD for an editable checkout and `unknown` when Git
  metadata is unavailable. Use a clean checkout for comparisons.
- `scenario.yaml` contains [resolved inputs](scenarios.md) including the effective seed.
- `trace.json` holds [ordered events](trace.md) including private truth.
- `episodes.csv` contains [loss metrics](metrics.md) with absent errors left
  blank. A trial without loss produces the header alone.

A completed trial can be `pass`, `fail`, `invalid` or `unscored`. The process
returns success for a completed batch even if a controller fails the benchmark.
The `contacts` column counts contact events, including continuations.
Malformed input, an overlapping spawn or a scripted target crossing a wall
yields `invalid` with an error message. The batch saves the resolved scenario
before checking [clearance](benchmarks.md). It records no controller contacts
for a rejected fixture. A process failure
or five-minute timeout yields `error`. Both retain the row and manifest,
allow later trials to run and cause a nonzero exit. These incomplete trials
lack replay evidence. Correct the input or environment and run a new batch.

Replay reruns the saved scenario in the current environment. It ignores the
original scenario path. Expect `Replay matched` only if the inputs, ordered
events, episode CSV, contacts, episode count, simulated duration and verdict
agree. Missing evidence or a mismatch produces a nonzero exit. Performance
samples and revision labels are outside this comparison. Use the same code
and environment to reproduce the original behaviour.

## Measurement scope

Each trial uses a fresh Python process. `wall_s` and `cpu_s` use
`time.perf_counter` and `time.process_time` in seconds around `run_trial`,
including reset, simulation and scoring. They exclude process startup, input
loading and output serialization. `simulated_s` is the virtual duration in
seconds. `peak_rss_bytes` records the child process peak resident memory
through scoring, including startup and loading. It uses
`resource.getrusage(RUSAGE_SELF).ru_maxrss`, converting Linux KiB to bytes
and retaining bytes on macOS. These figures exclude the batch parent and
do not establish savings against another simulator.
