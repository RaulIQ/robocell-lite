# Inspect a saved trace

Use the installed package and a fresh output name. The viewer reads a
[version 1 trace](trace.md) without running a controller, opening a window
or installing graphics libraries.

```sh
mkdir -p runs
python -m robocell_lite.viewer tests/fixtures/trace.json runs/playback.html
python -m robocell_lite.viewer tests/fixtures/trace.json runs/loss.svg --time 0.5
python -m robocell_lite.viewer tests/fixtures/trace.json runs/evidence.html --truth
```

Open the HTML file locally. Step with Previous and Next or focus the slider
and press the arrow keys. Every observation has a frame, including repeated
losses. The sample loses the marker at 0.5 s and sees it again at 1 s.
The HTML embeds every frame, so use `--time` for long traces. This writes
one SVG at the latest observation at or before the specified simulation
second. Both formats refuse to replace existing files.

The heading shows simulation time, the last reported controller mode and the
current delivery. **Miss** means a delivered camera frame had no detection.
**No frame** means no new camera frame arrived. Green points show delivered
marker positions at capture. Purple shows the prediction reported on this
tick and its endpoint. The blue disc and heading mark the estimated robot
pose. The cyan sector shows the current camera aperture and range, including
parts obstructed by walls. White cells are free, dark cells occupied and
grey cells unknown. World +y points up.

The default export omits evaluator truth. Add `--truth` to include orange
walls and a ring at the true target position on ticks with recorded world
state. The HTML checkbox hides or shows this layer. Hiding it leaves the
private data in that file. Omit the flag for an export without that layer.
