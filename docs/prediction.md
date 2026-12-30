# Compare two target forecasts

When a target disappears, is it better to hold the last position or extrapolate?
The [example](../examples/prediction.py) runs four headless trials and draws a
common-scale chart. It needs Python 3.12 or later and the Lite checkout.

```sh
python -m pip install -r requirements.txt -e .
python examples/prediction.py runs/prediction
cat runs/prediction/comparison.csv
python -m robocell_lite.viewer runs/prediction/stop-velocity.json runs/stop.html --truth
```

Open `runs/prediction/comparison.svg` locally. In `runs/stop.html`, step from
0.9 to 2.0 seconds. The purple endpoint predicts the **next** tick. The orange
ring shows the actual position **now**. Only this offline viewer and the
evaluator need access to truth. Omit `--truth` to exclude it from the HTML.

## Change one assumption

Both trials in each pair use the same [scenario](../scenarios/dropout.yaml),
seed 284, stationary robot and 10 Hz camera. The target starts at (1, 0) m
and moves along +x at 0.5 m/s. The camera suppresses detections captured
from 1.0 s inclusive to 2.0 s exclusive. Depth continues normally.

In the first pair the target keeps moving. In the second, the experiment
adds a single stop command at the start of the outage. The predictors see
the same evidence through 1.9 s in both conditions. To change the speed,
edit `scene.target.script[0].command.linear` in a copy of the YAML. In
`examples/prediction.py`, change the path in the `scenario.load` call inside
`compare` to that copy. Keep one outage with at least two prior detections
and a later reacquisition.

## Implement a predictor

`Tracking.step` accepts a public [observation](contracts.md). It retains the
last two distinct, increasing capture times for the configured marker ID.
Each method receives only these samples and the absolute time of the next
tick. To test another rule, replace one function in the pair in `compare`.
Keep robot motion, inputs and scoring fixed.

Given two sightings `(s, a)` and `(t, b)`, where positions are 2D vectors,
the constant-position rule returns `b`. The constant-velocity rule returns
`b + (b - a) * (u - t) / (t - s)` for the forecast time `u`.
Both wait for two samples, then emit one hypothesis per decision through
`action()["diagnostics"]`. Neither claims a validated path or commands motion.

## Check the result

The [offline score](metrics.md) averages Euclidean distance to truth in
metres. The first sampled miss at 1.0 s starts ten decisions. Their forecasts
cover 1.1 through 2.0 s, including the last prediction made **before** the
fresh detection arrives. Coverage is 10/10 for each trial. The observations
are exact, with no delay. The last detection before loss is at 0.9 s.

| Target motion | Constant position | Constant velocity |
| --- | ---: | ---: |
| Steady | 0.325 m | 0.000 m |
| Hidden stop | 0.050 m | 0.275 m |

At steady speed the last position falls behind by 0.10 to 0.55 m. Linear
extrapolation is exact up to floating-point rounding. After a hidden stop
the last position stays 0.05 m behind, while the extrapolation overshoots
by 0.05 to 0.50 m. The ranking depends on the motion assumption. Ten
endpoints from one outage are correlated measurements in a single trial.

## Reproduce the batch

The two resolved YAML files and four [JSON recordings](trace.md) preserve
the inputs, observations, predictions and evaluation truth. The CSV keeps
unrounded means. The example leaves trace revisions as `unknown`, so record
the checkout revision and environment alongside the results. Use a fresh
directory for each batch. The output excludes timing measurements.

```sh
git rev-parse HEAD
python -VV
python -m pip freeze
python examples/prediction.py runs/repeat
diff -qr runs/prediction runs/repeat
```

With identical code and environment, an empty diff confirms byte-for-byte
reproduction. This experiment isolates forecasting. It measures neither
robot recovery after loss nor transfer to a physical robot.
