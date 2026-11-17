# G1 + RH56DFTP Tactile Residual Controller

This example adds bilateral tactile feedback to a GR00T arm-and-hand policy:

```text
language + RGB + robot state
              |
          GR00T policy
              |
       base arm/hand action
              |
RH56 tactile history -> bilateral gate -> residual correction
              |
   input guard + execution safety
              |
          G1 + RH56DFTP
```

The active simulation route is MuJoCo. Isaac Sim, PyBullet, and the earlier
state-only simulator were retired after the MuJoCo G1 + RH56 model became the
main validation environment.

## Current Components

Core policy and safety:

- `schema.py`: observation and action schema.
- `tactile_history.py`: fixed-length tactile history.
- `tactile_input_guard.py`: invalid tactile input handling.
- `fake_tactile_residual.py`: interpretable bilateral residual controller.
- `gr00t/policy/tactile_residual_policy.py`: base plus residual policy wrapper.
- `gr00t/policy/execution_safety_policy.py`: command bounds, rate limits, and fallback.
- `run_policy.py`: minimal dry-run policy loop.

Replay, learning, and faults:

- `replay_adapter.py`, `run_replay.py`: NPZ replay and teacher-log generation.
- `tactile_state_estimator.py`: bilateral causal-TCN state estimator and multi-task loss.
- `tactile_state_dataset.py`: episode-safe 64-frame MuJoCo trajectory dataset.
- `train_tactile_state_overfit.py`: single-trajectory estimator overfit validation.
- `tactile_state_analysis.py`, `analyze_tactile_state_fingers.py`: per-finger and per-phase error analysis.
- `compare_tactile_state_variants.py`: weighted/focal/hysteresis ablation tables and plots.
- `generate_tactile_state_trajectories.py`: disjoint MuJoCo train/validation/test generator.
- `generate_tactile_state_v2.py`: V2 finger/contact supplement with an ungenerated test split.
- `audit_contact_recovery_trajectories.py`: per-cycle release/recontact/slip audit.
- `train_tactile_state_multitrajectory.py`: ring-weight search and per-finger threshold calibration.
- `evaluate_tactile_state_all_fingers.py`: frozen-checkpoint ten-finger test evaluation.
- `tactile_state_shadow.py`: frozen-checkpoint online observer with no action authority.
- `visualize_tactile_state_shadow.py`: online shadow predictions versus MuJoCo truth.
- `evaluate_tactile_state_shadow.py`: online per-finger F1, event latency, and transition metrics.
- `fault_injector.py`, `run_fault_replay.py`: deterministic tactile fault injection.
- `fault_metrics.py`, `run_fault_benchmark.py`: fault metrics and batch benchmark.
- `visualize_fault_benchmark.py`: fault benchmark summary plot.

Hardware boundary:

- `real_robot_adapter.py`: mock and real G1 + RH56 adapter contract.
- `inspire_dds_adapter.py`: raw Inspire DDS calibration, 1062-taxel to 16-channel
  mapping, causal state alignment, and read-only recorded-data replay.
- `inspire_contact_dataset.py`: gap-filtered 64-frame Contact-only windows from
  annotated real DDS trajectories.
- `train_inspire_contact.py`: trajectory-split real Contact training, validation
  threshold calibration, and independent test evaluation.
- `run_hardware_loop.py`: policy, safety, and adapter control loop.

MuJoCo:

- `rh56_joint_mapping.py`: 6D policy action to RH56 URDF mapping and tactile channels.
- `mujoco_v1.py`: G1 MJCF loading utilities used by later stages.
- `mujoco_rh56_v2.py`: RH56 attachment and portable scene composition.
- `mujoco_grasp_v3_1.py`: scripted approach, close, lift, and hold state machine.
- `mujoco_tactile_v3_2.py`: contact-to-tactile conversion and residual runtime.
- `mujoco_grasp_v3_2.py`: tactile closed-loop grasp.
- `mujoco_grasp_v3_3.py`: paired domain-randomization benchmark.
- `run_mujoco_grasp_v3_2.py`, `run_mujoco_grasp_v3_3.py`: active simulation entry points.
- `visualize_mujoco_grasp_v3_2.py`: single-rollout trace plot.
- `visualize_mujoco_grasp_v3_3.py`: paired benchmark plot.
- `visualize_mujoco_controller_ablation_v3_3.py`: four-controller ablation plot.
- `visualize_mujoco_contact_dynamics_v3_3.py`: factor-attribution plot.
- `visualize_mujoco_friction_sweep_v3_3.py`: sliding-friction sweep plot.

## Archived Baselines and Figures

The legacy teacher-supervised MLP residual baseline is retained under
`archive/legacy_residual/`. Four standalone architecture drawing scripts are
consolidated under `archive/architecture_figures/`. These are optional reference
and reproduction tools, separate from the active MuJoCo and real Contact path.
See [the archive index](archive/README.md) for the file mapping and commands.

Existing datasets, checkpoints, reports, and figure outputs remain in `outputs/`.
The legacy baseline tests are retained under `tests/gr00t/policy/archive/` and
remain discoverable by a full pytest run.

## Output Policy

All generated scenes, logs, checkpoints, reports, and plots are written below:

```text
examples/G1_RH56_TACTILE/outputs/
```

The directory is ignored by Git. Preserve or back up experiment trajectories,
checkpoints, and reports before cleaning generated artifacts: they are the
evidence behind the results below. Source robot assets remain under `assets/`.

## Quick Checks

Run the minimal rule-controller policy:

```bash
python examples/G1_RH56_TACTILE/run_policy.py
```

Run the mock hardware loop:

```bash
python examples/G1_RH56_TACTILE/run_hardware_loop.py \
  --adapter mock \
  --steps 100 \
  --no-sleep
```

Create a synthetic replay and teacher log:

```bash
python examples/G1_RH56_TACTILE/run_replay.py
```

Run a small fault benchmark:

```bash
python examples/G1_RH56_TACTILE/run_fault_benchmark.py \
  --fault-types nan,delay,noise \
  --fault-targets left,right \
  --start-steps 25 \
  --durations 5
```

Optionally reproduce the archived learned-residual baseline:

```bash
python examples/G1_RH56_TACTILE/archive/legacy_residual/train_learned_tactile_residual.py \
  --epochs 300 \
  --device cpu

python examples/G1_RH56_TACTILE/archive/legacy_residual/run_learned_residual_replay.py \
  --device cpu
```

## Tactile State Estimator V1

`tactile_state_estimator.py` is independent from the residual controller. It consumes tensors with
the following bilateral history contract:

```text
tactile, tactile delta, channel mask: (B, 2, H, 16)
hand q, hand dq:                    (B, 2, H, 6)
```

A shared per-frame MLP and causal dilated TCN process the left and right histories without mixing
them. The estimator returns a latent state for each hand, per-finger normal/tangential force,
contact and slip logits, per-channel sensor-health logits, auxiliary stability evidence, and force
uncertainty. It never consumes a GR00T action and never produces a residual action.

Run the focused CPU tests with external pytest plugins disabled:

```bash
TEST_CACHE_PATH=/tmp/groot-test-cache \
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
python -m pytest tests/gr00t/policy/test_tactile_state_estimator.py -q
```

## MuJoCo V3.2

Headless validation:

```bash
MUJOCO_GL=egl python examples/G1_RH56_TACTILE/run_mujoco_grasp_v3_2.py \
  --headless \
  --no-realtime \
  --require-success
```

Interactive visualization:

```bash
python examples/G1_RH56_TACTILE/run_mujoco_grasp_v3_2.py \
  --gui \
  --gl-backend glfw
```

Plot the saved trace:

```bash
python examples/G1_RH56_TACTILE/visualize_mujoco_grasp_v3_2.py
```

The default grasp uses `thumb_flex=0.4`; the earlier `0.8` command caused
progressive cylinder slip during long holds. The V3.2 trace includes the object
pose and finite-difference velocity relative to both hand bases. Trace schema v2
also records bilateral six-dimensional physical hand `q/dq`, per-finger normal
and tangential force, force-weighted contact tangential speed, contact/slip
labels, channel validity, and sensor-health labels. The total hand force and
torque about the object center include palm and structural contacts that are not
mapped to tactile channels. In the plot, positive world-Z force supports the
object and negative world-Z force pushes it downward. Use a longer hold to check
time-to-drop:

```bash
MUJOCO_GL=egl python examples/G1_RH56_TACTILE/run_mujoco_grasp_v3_2.py \
  --headless \
  --no-realtime \
  --hold-steps 10000
```

### Tactile-state dataset

`tactile_state_dataset.py` reads one trace, a list of traces, or a directory of
NPZ traces. It builds 64-frame histories independently inside each episode and
uses the final frame as the force/contact/slip/health/stability target:

```python
from tactile_state_dataset import TactileStateDataset

dataset = TactileStateDataset(
    "examples/G1_RH56_TACTILE/outputs/mujoco_grasp_v3_2_log.npz"
)
sample = dataset[0]
```

The returned input tensors have shapes `(2, 64, 16)` for tactile and validity,
and `(2, 64, 6)` for hand position/velocity. DataLoader batching adds the leading
batch dimension expected by `TactileStateEstimator`. Old traces must be
regenerated because they do not contain bilateral physical state or contact
velocity truth.

### Single-trajectory overfit

Generate an isolated schema-v2 trajectory:

```bash
MUJOCO_GL=egl python examples/G1_RH56_TACTILE/run_mujoco_grasp_v3_2.py \
  --headless \
  --no-realtime \
  --no-render \
  --generated-scene examples/G1_RH56_TACTILE/outputs/tactile_state_overfit_v1/generated_scene.xml \
  --trace examples/G1_RH56_TACTILE/outputs/tactile_state_overfit_v1/trajectory.npz \
  --report examples/G1_RH56_TACTILE/outputs/tactile_state_overfit_v1/trajectory_report.json \
  --require-success
```

Run the small-batch probe followed by full-trajectory overfitting:

```bash
python examples/G1_RH56_TACTILE/train_tactile_state_overfit.py \
  --input examples/G1_RH56_TACTILE/outputs/tactile_state_overfit_v1/trajectory.npz \
  --output-dir examples/G1_RH56_TACTILE/outputs/tactile_state_overfit_v1 \
  --probe-steps 400 \
  --epochs 15 \
  --device cpu
```

The run saves `metrics.json`, `training_history.csv`, a checkpoint, and
`overfit_diagnostics.png`. Pass/fail uses right-hand contact/slip F1,
force-range-normalized MAE, grasp-stability F1, and exact checkpoint reload.
The heteroscedastic force NLL can be negative because the network learns force
log variance; use force MAE and classification F1 to judge fit quality instead
of interpreting the signed total loss alone.

Generate detailed per-finger diagnostics from an existing checkpoint without
retraining:

```bash
python examples/G1_RH56_TACTILE/analyze_tactile_state_fingers.py \
  --input examples/G1_RH56_TACTILE/outputs/tactile_state_overfit_v1/trajectory.npz \
  --checkpoint examples/G1_RH56_TACTILE/outputs/tactile_state_overfit_v1/tactile_state_estimator_overfit.pt \
  --output-dir examples/G1_RH56_TACTILE/outputs/tactile_state_overfit_v1
```

This produces per-finger and phase-by-finger CSV tables, a machine-readable
JSON report, force traces, classification bars, and phase heatmaps. A finger
with no positive ground-truth events receives an undefined F1 instead of an
artificial perfect score; false-positive rate and force error remain available.

### Rare-finger weighting and label hysteresis

The overfit trainer can emphasize windows containing ring/little-finger contact
or slip transitions, apply per-finger positive-class weights, and use focal
binary classification loss. The following command is the first tested setting:

```bash
python examples/G1_RH56_TACTILE/train_tactile_state_overfit.py \
  --input examples/G1_RH56_TACTILE/outputs/tactile_state_overfit_v1/trajectory.npz \
  --output-dir examples/G1_RH56_TACTILE/outputs/tactile_state_ablation_v1/weighted_focal_hysteresis \
  --probe-steps 400 \
  --epochs 15 \
  --contact-positive-weights 1 1 1 2.5 1.75 \
  --slip-positive-weights 1 1 1 2.5 1.75 \
  --focal-gamma 1.5 \
  --rare-finger-positive-boost 1.0 \
  --rare-finger-transition-boost 3.0 \
  --transition-lookback 32 \
  --contact-release-force-threshold 0.03 \
  --contact-onset-frames 2 \
  --contact-release-frames 5 \
  --slip-release-speed-threshold 0.003 \
  --slip-onset-frames 2 \
  --slip-release-frames 5
```

The contact Schmitt trigger turns on above `0.05 N` for two frames and turns off
below `0.03 N` for five frames. Slip similarly uses `0.005/0.003 m/s`. These are
causal labels: no future frames leak into the current target. Keep the raw,
weighted-focal, and weighted-focal+hysteresis runs in separate directories,
then generate one comparison report:

```bash
python examples/G1_RH56_TACTILE/compare_tactile_state_variants.py
```

The comparison writes `tactile_state_ablation.csv`, `.json`, and `.png` under
`outputs/tactile_state_ablation_v1`. Label-transition counts are reported beside
precision/recall/F1 so a smoother label cannot be mistaken for a better model
without checking how much threshold chatter was removed.

### Multi-trajectory training and calibration

Generate seven training, four held-out validation, and three independent test
episodes. The splits use different object pose, radius, mass, friction, tactile
noise, delay, lift speed, finger commands, and random-seed combinations:

```bash
MUJOCO_GL=egl python examples/G1_RH56_TACTILE/generate_tactile_state_trajectories.py \
  --require-success
```

Run three independent ring-finger positive-weight candidates and calibrate
per-finger contact/slip thresholds only on the validation episodes:

```bash
python examples/G1_RH56_TACTILE/train_tactile_state_multitrajectory.py
```

The first run selected ring weight `1.75`. Its held-out aggregate ring contact
and slip F1 were `0.993` and `0.944`. The raw `0.5` thresholds performed within
`0.001` of the grid optima, so the deployable calibrated checkpoint keeps both
ring thresholds at `0.5`. Threshold changes require at least `0.005` validation
F1 gain and a resulting F1 of at least `0.7`; this prevents tiny validation
fluctuations or extreme low-quality thresholds from entering the checkpoint.

Reload the selected model and emit per-episode validation metrics:

```bash
python examples/G1_RH56_TACTILE/train_tactile_state_multitrajectory.py \
  --evaluate-checkpoint \
  examples/G1_RH56_TACTILE/outputs/tactile_state_multitrajectory_v1/training/tactile_state_estimator_best.pt
```

This writes `tactile_state_estimator_calibrated.pt`, per-episode CSV/JSON, and
`validation_episode_ring.png`. Current held-out ring contact F1 is at least
`0.989` across all three episodes; ring slip F1 is `0.996`, `0.825`, and `0.992`,
with the remaining weakness concentrated in the intermediate high-friction
scenario. Left-hand thresholds stay at `0.5` because these right-hand grasp
episodes contain no left-hand positive contact labels.

For the all-finger stage, train one fixed ring-weight model with episode-level
hand-swap views. This verifies the shared encoder and left/right output routing:

```bash
python examples/G1_RH56_TACTILE/train_tactile_state_multitrajectory.py \
  --output-dir examples/G1_RH56_TACTILE/outputs/tactile_state_multitrajectory_v1/training_all_fingers \
  --hand-swap-augmentation \
  --ring-weight-candidates 1.75 \
  --batch-size 256 \
  --epochs 8
```

Freeze and calibrate the checkpoint on validation episodes, then evaluate it
without parameter or threshold search on the test split:

```bash
python examples/G1_RH56_TACTILE/train_tactile_state_multitrajectory.py \
  --output-dir examples/G1_RH56_TACTILE/outputs/tactile_state_multitrajectory_v1/training_all_fingers \
  --hand-swap-augmentation \
  --batch-size 256 \
  --evaluate-checkpoint \
  examples/G1_RH56_TACTILE/outputs/tactile_state_multitrajectory_v1/training_all_fingers/tactile_state_estimator_best.pt

python examples/G1_RH56_TACTILE/evaluate_tactile_state_all_fingers.py \
  --checkpoint \
  examples/G1_RH56_TACTILE/outputs/tactile_state_multitrajectory_v1/training_all_fingers/tactile_state_estimator_calibrated.pt
```

The first frozen test gives right-hand contact/slip F1 of `0.972/0.972` for
thumb, `0.533/0.531` for index, `0.591/0.561` for middle, `0.911/0.918` for
ring, and `0.708/0.559` for little. All fingers satisfy the two-positive-episode
coverage rule, but only thumb and ring pass the `0.7` dual-state F1 rule. The
left rows are numerically identical because they are explicit hand-swapped
views of right-hand MuJoCo traces. They validate model equivariance and routing,
not physical left-hand contact or hardware asymmetry. Once this test set informs
the next optimization, it becomes a diagnostic set and must be replaced by a
new independent test split for the next final claim.

### Tactile-state estimator V2

V2 supplements the V1 training domain with per-finger command boundaries,
object pose/size/mass changes, low/high friction, lift speed, tactile smoothing,
noise, and delay. Generate train and validation trajectories first; do not
generate `test` until the frozen validation candidate passes every finger-state
criterion:

```bash
MUJOCO_GL=egl python examples/G1_RH56_TACTILE/generate_tactile_state_v2.py \
  --split train
MUJOCO_GL=egl python examples/G1_RH56_TACTILE/generate_tactile_state_v2.py \
  --split val
```

Train on the union of the V1 base set and V2 supplement. Multiple input paths
are episode-resolved and checked for train/validation overlap:

```bash
python examples/G1_RH56_TACTILE/train_tactile_state_multitrajectory.py \
  --train-input \
    examples/G1_RH56_TACTILE/outputs/tactile_state_multitrajectory_v1/data/train \
    examples/G1_RH56_TACTILE/outputs/tactile_state_v2/data/train \
  --val-input \
    examples/G1_RH56_TACTILE/outputs/tactile_state_multitrajectory_v1/data/val \
    examples/G1_RH56_TACTILE/outputs/tactile_state_v2/data/val \
  --output-dir examples/G1_RH56_TACTILE/outputs/tactile_state_v2/training \
  --hand-swap-augmentation \
  --ring-weight-candidates 1.75 \
  --index-positive-weight 1.3 \
  --middle-positive-weight 1.5 \
  --little-positive-weight 1.75 \
  --sampling-finger-indices 1 2 3 4 \
  --slip-speed-threshold 0.04 \
  --slip-release-speed-threshold 0.025
```

Six dynamic probe trajectories add two cycles each for the middle or little
finger. During hold, the nominal command performs a smooth release, an open
hold, recontact with a small closing overshoot, and a recovery hold. The
heuristic residual is disabled in these scenarios, and trace schema v4 records
the probe finger, cycle, and stage so every event remains attributable.

Audit the scripted physical events under both the legacy and proposed V2 slip
definitions:

```bash
python examples/G1_RH56_TACTILE/audit_contact_recovery_trajectories.py \
  --input examples/G1_RH56_TACTILE/outputs/tactile_state_v2/data \
  --output-dir examples/G1_RH56_TACTILE/outputs/tactile_state_v2/recovery_audit_legacy

python examples/G1_RH56_TACTILE/audit_contact_recovery_trajectories.py \
  --input examples/G1_RH56_TACTILE/outputs/tactile_state_v2/data \
  --output-dir examples/G1_RH56_TACTILE/outputs/tactile_state_v2/recovery_audit_v2_labels \
  --slip-threshold 0.04 \
  --slip-release-threshold 0.025
```

All `12/12` cycles pass release and recontact checks. The legacy
`0.005/0.003 m/s` slip thresholds classify stable MuJoCo contact motion as
continued slip and pass `0/12` recoveries. The training-only threshold sweep
selects the candidate `0.04/0.025 m/s`, under which `12/12` cycles contain
transient slip followed by stable recovery. This candidate must still pass the
full validation set before it is frozen.

The current combined V1+V2 data contains `24` training and `11` validation
episodes, while the four new V2 test scenarios remain ungenerated. The previous
Stage 3 candidate predates these dynamic traces and is not a released V2 model;
retrain and validate it before generating the independent test split, running
V2 Shadow qualification, or granting it Residual authority.

The first from-scratch run with `0.04/0.025 m/s` slip labels completed six
epochs and passed `5/10` right-hand finger-state validation rows. All Contact
rows pass: thumb `0.925`, index `0.936`, middle `0.779`, ring `0.951`, and
little `0.845`. All Slip rows fail: thumb `0.106`, index `0.581`, middle
`0.398`, ring `0.648`, and little `0.386`. Even validation-grid best Slip F1
remains below `0.7` for every finger (`0.349/0.584/0.416/0.651/0.546`). The
qualification result is stored in
`training_v2_labels/frozen_validation/validation_episode_report.json`; V2 test
generation and Shadow promotion remain blocked.

This is not a threshold-only failure. The current frame encoder receives
normal tactile channels, their temporal differences, validity, and hand
position/velocity, while Slip truth is defined by MuJoCo tangential contact
speed. V2 should next expose measured tangential force/shear features to the
estimator input (and later their real RH56 counterparts) before another Slip
training run. Increasing epochs or positive weights alone cannot repair missing
state observability.

### Read-only online shadow mode

Load the calibrated checkpoint inside the MuJoCo V3.2 loop without allowing its
outputs to reach the residual controller, gate, safety limiter, or robot action:

```bash
MUJOCO_GL=egl python examples/G1_RH56_TACTILE/run_mujoco_grasp_v3_2.py \
  --headless \
  --no-realtime \
  --no-render \
  --tactile-state-shadow-checkpoint \
  examples/G1_RH56_TACTILE/outputs/tactile_state_multitrajectory_v1/training_all_fingers/tactile_state_estimator_calibrated.pt \
  --tactile-state-shadow-decimation 5 \
  --generated-scene examples/G1_RH56_TACTILE/outputs/tactile_state_shadow_v1/generated_scene.xml \
  --trace examples/G1_RH56_TACTILE/outputs/tactile_state_shadow_v1/trajectory_shadow.npz \
  --report examples/G1_RH56_TACTILE/outputs/tactile_state_shadow_v1/report.json \
  --require-success
```

The observer warms up for the checkpoint's 64-frame history and then runs once
per configured decimation interval. Trace schema v4 stores latent state,
per-finger force, contact/slip probabilities and thresholded states, sensor
health, grasp stability, valid fraction, and inference latency. Warm-up entries
are NaN and carry `tactile_state_shadow_ready=false`; held estimates carry
`updated=false` so they cannot be mistaken for new inference results.

Visualize online predictions beside MuJoCo physical truth:

```bash
python examples/G1_RH56_TACTILE/visualize_tactile_state_shadow.py
```

Evaluate the deployable held state at every post-warm-up control step:

```bash
python examples/G1_RH56_TACTILE/evaluate_tactile_state_shadow.py
```

This writes `shadow_online_metrics.csv`, `.json`, and `.png`. Contact/slip truth
is rebuilt with the exact causal hysteresis configuration stored in the
checkpoint and trace. F1 uses all ready control steps, including estimates held
between decimated inference updates. Event latency measures the time from a
physical truth onset/release to a one-to-one matching predicted transition
before the next opposite truth transition; unmatched events are counted
separately. A prediction that remains permanently active therefore cannot claim
multiple physical onsets.
Prediction and truth transition counts are both reported, so fewer predicted
changes cannot be mistaken for improvement when they result from missed events.

The first local CPU run completed all `4900` steps with a successful grasp,
`4837` ready steps, and `968` shadow inferences at decimation `5`. Mean/max
inference latency was `3.05/24.06 ms`. Sampled online latent outputs matched
direct offline inference exactly, and nominal/corrected action arrays matched
the same non-shadow baseline with zero maximum absolute difference.

On this nominal right-hand trajectory, thumb, index, middle, and little pass the
`0.7` Contact/Slip F1 rule; `9/10` right-hand finger-state rows pass in total.
Ring contact/slip F1 is `0.699/0.700`, with `36` physical transitions but only
`5/7` predicted transitions. Little-finger slip F1 is `0.857`, but its mean
detected onset delay is `704 ms` and it produces `23` predicted transitions for
`8` physical transitions. These online event failures define the V2 data target:
add ring/little contact-release, partial-slip/recovery, and threshold-boundary
segments. This trajectory is now a diagnostic Shadow trace, not an independent
V2 test set. The left hand has no positive events in this trajectory and is
reported as uncovered rather than treated as evidence of left-hand accuracy.

### Robust object-relative whole-body IK

The default motion planner now uses object-relative 6D whole-body IK. The
pregrasp palm target is expressed in the object frame, so object translation
and yaw automatically move the target. Every lift waypoint solves both the
position and rotation Jacobians from `mj_jacBody`, while the palm orientation
is locked to the pregrasp orientation.

The redundant IK coordinates are right-arm joints plus a tightly limited waist
yaw. A natural-pose null-space task emphasizes shoulder roll, shoulder yaw, and
elbow posture; a right-elbow outward target avoids the former inward-folded
solution. Waist motion has a higher regularization weight than arm motion.
Elbow-to-torso and wrist-to-table clearance tasks are checked after planning,
and an unsafe or unreachable plan is rejected before simulation starts.

Useful robust-IK overrides include:

```bash
python examples/G1_RH56_TACTILE/run_mujoco_grasp_v3_2.py \
  --gui \
  --gl-backend glfw \
  --pregrasp-palm-position-object -0.15117 -0.01784 -0.01383 \
  --pregrasp-palm-quaternion-object 0.66742 0.00387 0.74467 -0.00028 \
  --ik-elbow-outward-offset 0.18 \
  --ik-waist-yaw-limit 0.12
```

The quaternion order is `W X Y Z`; positions and clearances are in meters.
Use `--natural-arm-positions` to tune the preferred null-space posture.

For direct comparison with the previous position-only solver, enable the
legacy fixed-joint pregrasp explicitly:

```bash
python examples/G1_RH56_TACTILE/run_mujoco_grasp_v3_2.py \
  --gui \
  --gl-backend glfw \
  --legacy-joint-pregrasp \
  --pregrasp-arm-positions -0.74 0.09 -1.37 1.39 -1.17 -0.72 0.01
```

### Adaptive low-friction stabilization

Enable the first adaptive controller version:

```bash
MUJOCO_GL=egl python examples/G1_RH56_TACTILE/run_mujoco_grasp_v3_2.py \
  --adaptive-stabilization \
  --headless \
  --no-realtime \
  --require-success
```

The recommended first version scales only positive closing residuals when
finger-force history becomes highly variable. Stable contacts keep gain near
one. Slip hysteresis and emergency cooldown are implemented as experimental
ablations and stay disabled unless explicitly requested:

```bash
python examples/G1_RH56_TACTILE/run_mujoco_grasp_v3_2.py \
  --adaptive-stabilization \
  --enable-slip-hysteresis \
  --enable-emergency-cooldown \
  --gui \
  --gl-backend glfw
```

Relevant tuning flags are `--adaptive-gain-min`, `--adaptive-std-start`,
`--adaptive-std-full`, `--slip-confirm-updates`, `--slip-release-updates`, and
`--emergency-cooldown-steps`.

### Slip confidence from contact forces

Enable the first force-ratio slip detector:

```bash
MUJOCO_GL=egl python examples/G1_RH56_TACTILE/run_mujoco_grasp_v3_2.py \
  --slip-confidence \
  --adaptive-stabilization \
  --headless \
  --no-realtime
```

For each finger, the controller computes `Ft/Fn` from summed MuJoCo contact
forces. The ratio becomes a continuous friction-utilization score between
`--slip-ratio-onset` and `--slip-ratio-full`. A falling normal-force history
raises confidence, static tangential loading stays below the trigger, and the
positive closing residual is scaled by confidence. The trace stores
`right_tangent_normal_ratio` and `right_slip_confidence`.

## MuJoCo V3.3

Run the paired robustness benchmark:

```bash
MUJOCO_GL=egl python examples/G1_RH56_TACTILE/run_mujoco_grasp_v3_3.py \
  --cases 12 \
  --trace-policy failures
```

Run single-factor contact attribution:

```bash
MUJOCO_GL=egl python examples/G1_RH56_TACTILE/run_mujoco_grasp_v3_3.py \
  --study contact-attribution \
  --samples-per-factor 5 \
  --factors friction,noise,delay,combined \
  --trace-policy failures

python examples/G1_RH56_TACTILE/visualize_mujoco_contact_dynamics_v3_3.py
```

Run a denser friction-only sweep:

```bash
MUJOCO_GL=egl python examples/G1_RH56_TACTILE/run_mujoco_grasp_v3_3.py \
  --study contact-attribution \
  --factors friction \
  --samples-per-factor 9 \
  --output-dir examples/G1_RH56_TACTILE/outputs/mujoco_grasp_v3_3/friction_sweep \
  --trace-policy failures

python examples/G1_RH56_TACTILE/visualize_mujoco_friction_sweep_v3_3.py
```

Run the adaptive-gain friction sweep:

```bash
MUJOCO_GL=egl python examples/G1_RH56_TACTILE/run_mujoco_grasp_v3_3.py \
  --study contact-attribution \
  --factors friction \
  --samples-per-factor 7 \
  --adaptive-stabilization \
  --output-dir examples/G1_RH56_TACTILE/outputs/mujoco_grasp_v3_3/adaptive_gain_friction_sweep_7
```

Compare it with a fixed-gain sweep:

```bash
python examples/G1_RH56_TACTILE/visualize_mujoco_friction_sweep_v3_3.py \
  --input examples/G1_RH56_TACTILE/outputs/mujoco_grasp_v3_3/adaptive_gain_friction_sweep_7/benchmark_pairs.csv \
  --reference-input examples/G1_RH56_TACTILE/outputs/mujoco_grasp_v3_3/fixed_gain_friction_sweep_7/benchmark_pairs.csv \
  --output examples/G1_RH56_TACTILE/outputs/mujoco_grasp_v3_3/adaptive_gain_friction_sweep_7/fixed_vs_adaptive_gain.png
```

Run repeated randomized scenes over the 1.2-1.9 friction interval:

```bash
MUJOCO_GL=egl python examples/G1_RH56_TACTILE/run_mujoco_grasp_v3_3.py \
  --study low-friction-repeat \
  --friction-range 1.2 1.9 \
  --friction-levels 4 \
  --repeats-per-level 3 \
  --shapes cylinder \
  --baseline-controller legacy-slip \
  --slip-confidence \
  --adaptive-stabilization \
  --trace-policy failures \
  --output-dir examples/G1_RH56_TACTILE/outputs/mujoco_grasp_v3_3/low_friction_repeat_confidence_thumb04_v2

python examples/G1_RH56_TACTILE/visualize_mujoco_friction_sweep_v3_3.py \
  --input examples/G1_RH56_TACTILE/outputs/mujoco_grasp_v3_3/low_friction_repeat_confidence_thumb04_v2/benchmark_pairs.csv \
  --title "MuJoCo V3.3 Current Low-friction Baseline (Thumb Flex 0.4)" \
  --output examples/G1_RH56_TACTILE/outputs/mujoco_grasp_v3_3/low_friction_repeat_confidence_thumb04_v2/current_baseline.png
```

Each friction level receives the same number of trials. Mass, size, XY
position, yaw, and optionally shape are randomized for every repeat.
`benchmark_summary.json` contains `by_friction_level`; the CSV rows also retain
`friction_level_index`, `repeat_index`, and slip-confidence metrics.

V3.3 compares the same randomized scenario with residual control disabled and
enabled. `benchmark_success` requires a successful grasp and no post-lift drop.
With `--baseline-controller legacy-slip`, both runs use residual control and the
paired comparison isolates the legacy force-drop detector from slip confidence.

Run the four-controller ablation on the same 12 randomized low-friction scenes:

```bash
MUJOCO_GL=egl python examples/G1_RH56_TACTILE/run_mujoco_grasp_v3_3.py \
  --study controller-ablation \
  --friction-range 1.2 1.9 \
  --friction-levels 4 \
  --repeats-per-level 3 \
  --shapes cylinder \
  --adaptive-stabilization \
  --trace-policy failures \
  --output-dir examples/G1_RH56_TACTILE/outputs/mujoco_grasp_v3_3/controller_ablation_thumb04_v1

python examples/G1_RH56_TACTILE/visualize_mujoco_controller_ablation_v3_3.py \
  --input examples/G1_RH56_TACTILE/outputs/mujoco_grasp_v3_3/controller_ablation_thumb04_v1/controller_ablation_runs.csv \
  --output examples/G1_RH56_TACTILE/outputs/mujoco_grasp_v3_3/controller_ablation_thumb04_v1/controller_ablation.png
```

The variants are A: no residual, B: legacy normal-force-drop recovery, C:
tangential/normal-force slip confidence, and D: C with positive thumb-flex
residual blocked. Negative thumb residual remains available for protective
opening. The CSV exports relative vertical drift, maximum downward slip,
cylinder-axis change, signed thumb force, all-hand torque, contact-collapse
time, and post-lift time-to-drop. Outcome rates use every completed run, while
the plot's grasp-quality panels and the `successful_mean_*` summary fields
exclude failed grasps. The JSON also reports metrics over cases where all four
variants succeeded, enabling a paired quality comparison.

## Real Adapter Work

`RealG1Rh56Adapter` intentionally raises `NotImplementedError` for hardware I/O.
Implement these methods when the hand is available:

1. `connect`
2. `read_observation`
3. `send_action`
4. `get_safe_hold_action`
5. `close`

Keep unit conversion, timestamp checks, communication watchdogs, and emergency
stop handling inside the adapter. The policy should continue to consume the
same schema used by replay and MuJoCo.

Annotated Inspire recordings use a trial-level identity plus timestamped event
transitions. For example, record five light index-top contact/release cycles in
one file:

```bash
cd /home/wdr/inspire_hand_ws
conda activate inspire_hand
python inspire_hand_sdk/example/record_dds_raw.py \
  --hand right \
  --duration-s 0 \
  --network-interface enp3s0 \
  --device-ip 192.168.123.211 \
  --trial-id R_index_top_light_001 \
  --finger index \
  --region top \
  --pressure-level light \
  --output recordings/calibration/R_index_top_light_001.npz
```

During recording, enter `b`, `c`, `h`, `r`, `s`, and `v` for baseline,
contact-on, hold, release, slip-on, and slip-recovery. Enter `q` to save and
finish. A command may override trial metadata, for example
`c finger=index region=top level=light note="first contact"`. The v2 raw schema
stores host monotonic/wall timestamps and all annotation fields beside DDS
state, control, and tactile streams. The replay adapter expands these events
causally into frame-level Contact/Slip labels and marks frames before the first
experimental event as unsupervised.

Qualify one recording, or every NPZ file in a directory, before using it for
training:

```bash
python examples/G1_RH56_TACTILE/audit_inspire_dds_recording.py \
  --input /home/wdr/inspire_hand_ws/recordings/calibration \
  --output-dir examples/G1_RH56_TACTILE/outputs/inspire_dds_audit/calibration
```

The audit writes one JSON report per recording and an `audit_summary.csv` for
the complete batch. It checks DDS rates and callback gaps, causal state
alignment, recorder-side invalid callbacks, event order, baseline duration,
boundary-masked supervised coverage, expected tactile-patch response, baseline
noise, constant taxels, and saturation. `FAIL` means the file should not enter
the dataset, `WARN` means it remains usable only after review, and `PASS` means
all configured acceptance checks passed. Add `--strict-warnings` when a batch
pipeline should return a nonzero exit code for warnings as well as failures.

Create a synchronized diagnostic dashboard for a single real recording:

```bash
python examples/G1_RH56_TACTILE/visualize_inspire_dds_recording.py \
  --input /home/wdr/inspire_hand_ws/recordings/calibration/R_index_top_light_001.npz \
  --output examples/G1_RH56_TACTILE/outputs/inspire_dds_audit/R_index_top_light_001.png \
  --channel auto
```

The dashboard shows the 16-channel tactile history, the strongest (or selected)
channel and active-taxel count, its peak raw taxel matrix, aligned six-joint
state, frame-level Contact/Slip labels, event boundaries, and DDS callback
jitter. Use `--channel index_top` to inspect a specific patch and
`--no-taxel-values` for a cleaner matrix when preparing presentation figures.

Build real 64-frame windows and train only the estimator's Contact head after
the five controlled-finger recordings have passed audit:

```bash
python examples/G1_RH56_TACTILE/train_inspire_contact.py \
  --data-dir /home/wdr/inspire_hand_ws/recordings/calibration \
  --train-pattern '*_001.npz' \
  --validation-pattern '*_002.npz' \
  --test-pattern '*_003.npz' \
  --epochs 30 \
  --device cpu \
  --output-dir examples/G1_RH56_TACTILE/outputs/inspire_contact_v1
```

This is a trajectory-level split: no 64-frame window from one recording is
allowed to appear in multiple sets. A window is rejected if it crosses a
tactile callback gap above `0.1 s`, contains invalid aligned state, or ends
within `0.3 s` of an annotation event. In each controlled single-finger trial,
the annotated finger follows the Contact event state, the other four fingers
are supervised negatives, and the unrecorded hand is masked rather than called
negative. Validation trajectories calibrate one threshold per observed finger;
the `003` trajectories are evaluated only after the best validation checkpoint
has been selected.

Outputs include `inspire_contact_estimator.pt`, `contact_report.json`, per-finger
validation/test CSV files, frame-level `test_predictions.csv`, and
`contact_training_summary.png`. This checkpoint supervises **Contact only**.
The raw tactile values remain normalized intensity proxies rather than force in
newtons, and its force, slip, health, and stability heads must not be interpreted
until corresponding real labels are collected and trained.

Before collecting more data, isolate a weak finger and verify that the same
trajectory can be memorized. This is a label/alignment diagnostic, not a
generalization result:

```bash
python examples/G1_RH56_TACTILE/train_inspire_contact.py \
  --overfit-input /home/wdr/inspire_hand_ws/recordings/calibration/R_thumb_top_light_001.npz \
  --epochs 100 \
  --learning-rate 3e-4 \
  --device cpu \
  --output-dir examples/G1_RH56_TACTILE/outputs/inspire_contact_overfit_thumb
```

Replace the input with `R_middle_top_light_001.npz` and use a different output
directory for the middle finger. The output report states explicitly that
training and evaluation used the same trajectory. Treat target-finger F1 above
`0.98`, a smooth probability transition, and checkpoint reload error near zero
as the overfit sanity-check target; do not report it as held-out performance.

The first hardware-boundary stage is available as a read-only raw DDS replay.
It uses the first three seconds as a per-taxel baseline, reduces the 17 physical
patches to the existing 16-channel order (the full palm matrix remains available
on the raw log), and aligns each tactile callback with the latest preceding hand
state. This replay intentionally emits blank RGB and zero G1/other-hand state, so
it is for preprocessing, gate, and tactile-estimator Shadow checks rather than
GR00T task evaluation:

```bash
python examples/G1_RH56_TACTILE/run_hardware_loop.py \
  --adapter dds-replay \
  --dds-recording /home/wdr/inspire_hand_ws/recordings/right_test_001.npz \
  --steps 923 \
  --no-sleep \
  --output examples/G1_RH56_TACTILE/outputs/right_test_001_adapter_log.npz
```

The 16 channels are ordered as four thumb patches followed by three patches
each for index, middle, ring, and little fingers. Values are baseline-corrected
raw intensity proxies in `[0, 1]`, not calibrated newtons. Do not use a
simulation-trained estimator's force outputs as physical measurements until a
real-data calibration and fine-tuning pass has been completed.

Run the frozen V2 estimator with no control authority and retain every input
and prediction for offline inspection:

```bash
python examples/G1_RH56_TACTILE/run_inspire_dds_shadow.py \
  --input /home/wdr/inspire_hand_ws/recordings/right_test_001.npz \
  --checkpoint examples/G1_RH56_TACTILE/outputs/tactile_state_v2/training_v2_labels/frozen_validation/tactile_state_estimator_calibrated.pt \
  --output examples/G1_RH56_TACTILE/outputs/right_test_001_shadow.npz \
  --device cpu
```

This manual-press recording has no force, contact, or slip ground truth, so the
Shadow output is valid for interface and temporal-response inspection but not
for Contact/Slip F1 or force-error claims.

## Tests

Focused CPU/MuJoCo tests:

```bash
MUJOCO_GL=egl PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest \
  tests/gr00t/policy/test_tactile_history.py \
  tests/gr00t/policy/test_tactile_fault_injector.py \
  tests/gr00t/policy/test_fault_metrics.py \
  tests/gr00t/policy/test_fault_benchmark.py \
  tests/gr00t/policy/test_real_robot_adapter.py \
  tests/gr00t/policy/test_rh56_joint_mapping.py \
  tests/gr00t/policy/test_mujoco_v1.py \
  tests/gr00t/policy/test_mujoco_rh56_v2.py \
  tests/gr00t/policy/test_mujoco_grasp_v3_1.py \
  tests/gr00t/policy/test_mujoco_tactile_v3_2.py \
  tests/gr00t/policy/test_mujoco_grasp_v3_2.py \
  tests/gr00t/policy/test_mujoco_grasp_v3_3.py \
  tests/gr00t/policy/test_inspire_contact_training.py \
  tests/gr00t/policy/test_tactile_state_dataset.py \
  tests/gr00t/policy/test_tactile_state_estimator.py \
  tests/gr00t/policy/test_tactile_state_analysis.py \
  tests/gr00t/policy/test_tactile_state_overfit.py \
  tests/gr00t/policy/test_tactile_state_multitrajectory.py \
  tests/gr00t/policy/test_tactile_state_shadow.py
```
