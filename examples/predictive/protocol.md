# Predictive in Lite · prospective protocol 1

Base b2cde328debde15a0ae8c8b2e03bba6cbd95005c. Freeze this document before
implementation. Hash the evaluator, split generator, resolved YAML and policy
before opening the held-out results. Preserve every run under a fresh directory.
Only development scenes may inform design. If logic changes after unblinding,
label the original set exploratory and confirm on fresh geometries.

## Design

Use Lite v1 files and its configurable simulation loop as in examples/prediction.py.
No modifications to the simulator or Gym API. Use exact localization, initially
unknown 0.1 m grid, noiseless samples, seed 284, 0.1 s steps, zero latency,
5 Hz depth, 35 rays, 10 Hz detections, 2.8 rad aperture, 0.1–9 m range.
Start at (0,0), radius 0.2 m, brake 2 m/s², command cap 0.22 m/s,
desired distance 1 m, ID blue. Masks affect marker capture only.

* Development uses the pilot bend based on scenarios/bend.yaml. Target (1,0)
  to (5,0), rest and rotate for 1 s, travel 2.4 m, stop. Incoming widths
  1.2 and 2 m, exit 2 m, speeds 0.2 and 0.4 m/s. Unmasked and equal 5 s
  masks beginning 0.5 or 1 s early. Shift grid origin by ±1 mm on the
  narrow slow 0.5 s case, with identical physics and raw prefix.
* Hold out at least two fresh geometries per sign varying corner, widths,
  lengths and robot heading. Include slow and fast, early and late visibility,
  no mask and both matched masks. Include straight, dead end, hidden stop,
  reversal and indistinguishable T choices. Include a physical occlusion where
  moving may reveal a stationary final target while waiting fails.
* After both signs pass, test two successive bends. Advance to three then four
  only after successful anticipation of each. Score each separately.
  Record negative and late cases. No sample-size or population inference.

## A · paired forecasting

Replay delivered observations from the CV rollout for both policies, ignoring
new actions. Use the same last two increasing capture times for one ID, constant
speed and origin at the last detection. CV extrapolates the displacement vector.
Predictive may bend along a uniquely supported orthogonal passage with a fixed
one-second rotation prior. Recompute from the original capture on new maps.
Record path and coordinates separately at issue, never revise past estimates.
Compare at +0.1, +0.5, +1, +2 and +3 s. Primary horizon 3 s leaves at least
1 s of exit movement after a 1 s lead and 1 s rotation. Eligible issues start
at the first delivered sampled miss after detection, strictly before rotation.
Require forecast time strictly after rotation ends and before fresh detection
and within the trace. Keep all other times as secondary strata.

Independent observability uses only the delivered map probed by the evaluator
at the true bend. Require free exit samples at 0.1 through 0.4 m by 0.1 m
and 0.3 m beyond the incoming half-width, plus frontal and opposite occupied
boundaries, allowing 0.15 m (cell diagonal rounded up) around probes.
Early means available strictly before rotation. Keep late cases in totals.
Judge the first directed path during loss. Require corner error ≤0.25 m
(two cells plus half a cell), direction within 15 degrees (about one cell
lateral per four forward), ≥0.3 m exit (three cells) and lead ≥0.1 s (one tick).
Log wrong first turns, corrections, abstentions, and known occupied crossings.
H1 requires at least one such early success per held-out sign with early
availability and zero invented turns on straight or arbitrary forks.
A path first issued at or after rotation is reconstruction only.

H2 requires ≥80% Predictive coverage over eligible issues (allow at most one
miss per five decisions at shortest lead), mean paired Euclidean error reduction
≥0.10 m (one cell), and more improved than worsened held-out bend scenes.
Report per-scene coverage and common interval counts and lengths at 10 Hz.
Compute error on common times only, average within scene then equally over
scenes with common evidence. No zero imputation. Report straight separately.
Group related masks by geometry as a sensitivity check. Missing estimates
remain in coverage. Zero opportunities means insufficient evidence.

## B · closed loop

Run CV, Predictive, frozen loss map for prediction, passive without exploratory
approach and waiting throughout loss. Same observation schedule, robot limits,
safety and following policy. Test prefix equality through first loss observation
and up to but excluding its command. Also compare hidden-route twins before
divergent evidence. An absent delivery is no miss. Use Lite last capture, lost,
fresh and accepted Follow timing. Record mask versus physical visibility,
travel, distance error, repeated losses and contacts. Check continuous same-ID
Follow over 1, 2 and 3 s after return, never credit truncated windows.

H3 demonstration requires fresh same-ID and Follow within 16 s of last capture,
≥2 s uninterrupted retention and no contacts. Report all configurations and
paired first losses. A geometry benefit requires more paired successes than CV
and at least one gain over waiting in that stratum. Separate masks from real
occlusion. Compare frozen and passive separately. A stopped robot that recovers
on detector reactivation provides no evidence for motion. Never credit no loss.
No claims beyond these deterministic Lite scenes.
