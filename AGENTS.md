# Working on RoboCell Lite

Read [README.md](README.md) as the project specification. Lite is a
general-purpose, headless 2D environment for studying mobile robotics
algorithms. The first example explores target trajectory prediction and
recovery under partial observation. Prioritize testable research questions,
reproducibility and computational cost. Add a model, tool or dependency only
when the experiment requires it. Keep robotics middleware and platform
adapters outside Lite. Avoid copying production algorithms into the simulator.

## Preserve the experiment

- Use Gymnasium as the supported Python API for running experiments.
  Preserve version 1 scenario and trace formats, deterministic results
  and immutable snapshots. Keep the [simulation records](docs/contracts.md)
  internal. Update all in-tree consumers when those records change.
- The simulator owns geometry, scripted motion, contact, time and sensing.
  Controllers receive only delivered observations. Keep predictors separate
  from motion policies. Only the evaluator can use hidden truth for scoring.
- Use metres, seconds, radians and fixed virtual ticks. Distinguish capture
  from delivery, a sampled miss from no frame, and occlusion from dropout.
  Scenario settings control geometry, motion limits, optics, timing and grid
  resolution. Version 1 assumes exact localization, noiseless samples and
  an initially unknown map. Document any change to these assumptions.
- Compare predictors on identical evidence. Record the resolved inputs,
  seeds, revisions and settings. Preserve failures and missing predictions.
  Separate resource measurements from deterministic traces. Claims about
  another environment require independent evidence.

## Make a focused change

1. Read [issue #1](https://github.com/RaulIQ/robocell-lite/issues/1), the
   relevant issue, prerequisites and open pull requests. Check the directory,
   branch and working tree. Start from updated main in a dedicated worktree
   on a branch named with the issue number. Preserve existing work.
2. Write a failing behavioral test before changing code. Use an analytical
   reference or a minimal reproducible scenario. Make the smallest change
   that passes. Keep public interfaces stable during style or typing work.
3. Run focused tests, the relevant [model checks](docs/validation.md) and
   the [development checks](CONTRIBUTING.md) before integration. Keep checks
   intact. Put generated evidence under a fresh directory in `runs/`.
4. Write code, documentation, issues and pull requests in English. Record
   the issue, verification commands, results and limits in the pull request.
   Require independent review and passing CI. Respect repository protections
   and push or merge only with authorization. Update #1 with actual progress.
5. Search for duplicates before filing a separate reproducible defect.
   Prioritize issues that affect correctness or experiment validity. Defer
   unrelated tooling, cosmetic changes and speculative refactoring.

## Recovery-v0

Keep [Recovery-v0](docs/recovery.md) the default experiment entry point.
Only `src/robocell_lite/environment.py` may import Gymnasium in the package.
Limit that file to registration, spaces, standard API signatures and delegation.
Put validation, simulation, perception, scoring and termination in audited
modules. Audit the entire `src/robocell_lite` package with pytest-eo.
Never add another EO exclusion. Run the full audit, the interface
checks in CONTRIBUTING.md and the shared contract tests before review.
Keep the optional install independent of ROS, Docker, MuJoCo and a display.
