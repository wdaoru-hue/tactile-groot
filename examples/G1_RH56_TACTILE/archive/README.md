# Optional baselines and architecture figures

This directory preserves work outside the active MuJoCo tactile-control and
real Inspire Contact-estimation path. Archiving changes file locations, not the
algorithms or the status of their experimental results.

## File mapping

All source files below previously lived directly in `examples/G1_RH56_TACTILE/`.

| Previous filename | Archived location | Purpose |
| --- | --- | --- |
| `learned_tactile_residual.py` | `legacy_residual/learned_tactile_residual.py` | Direct-feature MLP baseline |
| `train_learned_tactile_residual.py` | `legacy_residual/train_learned_tactile_residual.py` | Teacher-supervised training |
| `run_learned_residual_replay.py` | `legacy_residual/run_learned_residual_replay.py` | Baseline replay |
| `visualize_overall_architecture.py` | `architecture_figures/visualize_overall_architecture.py` | Overall architecture drawing |
| `visualize_fast_slow_architecture.py` | `architecture_figures/visualize_fast_slow_architecture.py` | Proposed fast/slow architecture drawing |
| `visualize_tactile_encoder_architecture.py` | `architecture_figures/visualize_tactile_encoder_architecture.py` | Encoder architecture drawing |
| `visualize_tactile_residual_algorithm.py` | `architecture_figures/visualize_tactile_residual_algorithm.py` | Residual-controller drawing |

The baseline test moved from `tests/gr00t/policy/test_learned_tactile_residual.py`
to `tests/gr00t/policy/archive/test_learned_tactile_residual.py`. Full pytest
discovery still includes it. No compatibility launchers remain at the old paths;
use the commands below for reproduction.

## Reproduce the MLP baseline

Run from the repository root with the project dependencies available:

```bash
python examples/G1_RH56_TACTILE/run_replay.py
python examples/G1_RH56_TACTILE/archive/legacy_residual/train_learned_tactile_residual.py \
  --epochs 300 --device cpu
python examples/G1_RH56_TACTILE/archive/legacy_residual/run_learned_residual_replay.py \
  --device cpu
```

The baseline reuses the active replay, tactile-history, schema, and safety
modules. Its default input and output paths still point to the original
`examples/G1_RH56_TACTILE/outputs/` directory. Existing checkpoints were not moved.

Run the retained baseline tests independently:

```bash
TEST_CACHE_PATH=/tmp/groot-test-cache PYTHONDONTWRITEBYTECODE=1 \
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest \
  tests/gr00t/policy/archive/test_learned_tactile_residual.py -q -p no:cacheprovider
```

For an active-policy test run without archived baseline tests, select
`tests/gr00t/policy` and add `--ignore=tests/gr00t/policy/archive`.

## Regenerate architecture drawings

```bash
python examples/G1_RH56_TACTILE/archive/architecture_figures/visualize_overall_architecture.py
python examples/G1_RH56_TACTILE/archive/architecture_figures/visualize_fast_slow_architecture.py
python examples/G1_RH56_TACTILE/archive/architecture_figures/visualize_tactile_encoder_architecture.py
python examples/G1_RH56_TACTILE/archive/architecture_figures/visualize_tactile_residual_algorithm.py
```

Default outputs remain under `outputs/ppt/` or `outputs/paper/` in the parent
example. Each script accepts `--output-prefix` and `--dpi`. These drawings may
include proposed components; a diagram does not establish deployment readiness.

## Retained in place

- `mujoco_v1.py`, `mujoco_rh56_v2.py`, and `mujoco_grasp_v3_1.py` are dependencies
  of the current simulation and remain active despite their versioned names.
- Experiment data, checkpoints, reports, and existing figures remain in
  `outputs/`; archive or back them up separately before any artifact cleanup.
- The upstream LIBERO, SimplerEnv, robocasa, DROID, SO100, background-suppression,
  and platform-deployment files and tests remain in their original locations.
  Their cross-directory references are preserved for optional future use.

To restore a baseline to the active path, move its files and tests together,
update the import roots and documented commands, and run the retained tests.
