# Reproducing the reported results

## Current status

**A fresh checkout is not sufficient to reproduce the paper's quantitative results.** It can build and run parts of the ROS pipeline after external setup, and the detector now has portable model-path configuration. However, the checked-in collection runner is not the paper's benchmark runner, and the results shown on the project page cannot be regenerated from this repository alone.

The project page describes simulation runs as 10 trials × 5 strawberries × 5 synthetic occlusion conditions, physical-robot runs as 5 trials × 4 strawberries × 6 conditions, and five diagnostic ablations. These are high-level counts, not a fully specified benchmark manifest. Do not infer the exact condition values, trial randomization, baselines, or metric denominators from those counts; obtain and publish the paper's authoritative protocol and per-trial data before claiming a reproduction.

## What is present

- ROS 2 source, robot/MoveIt configuration, launch scripts, and YOLO detector weights that are checked into this repository.
- An asset preflight script, a portable PointAttN/Contact-GraspNet runtime resolver, and launch-time environment overrides.
- The AC-GOM collection script and collector, which can record candidate-grasp execution outcomes to CSV.
- A target-level CSV schema and metric aggregator. The aggregator computes trial-level mean and sample standard deviation for success over attempts, attempt rate, and overall success when complete target records are supplied.
- A machine-readable summary of the arXiv v3 protocol and a script that generates its blank target schedule; blank values are placeholders, not results.
- Simulation and real-robot setup guides.

## What is missing or incomplete

1. **Runtime assets are external.** The Isaac Sim scene and its referenced content are not included; set `UNCLE_CONTENT_ROOT` to a separately obtained bundle. PointAttN and Contact-GraspNet source/checkpoints are also external. SAM 2 has an official direct download, and the custom YOLO file is in this repository; the custom PointAttN checkpoint, exact PyTorch Contact-GraspNet checkpoint, and full scene bundle have no verified public download links. [`ASSET_SOURCES.md`](ASSET_SOURCES.md) records the current URLs/status, sizes, and local checksums. The repository still lacks downloadable, versioned bundles with confirmed redistribution licenses.
2. **The environment is not locked.** The guides mention ROS 2 Humble and Isaac Sim 5/6, but do not pin a tested Isaac Sim build, NVIDIA driver/CUDA/PyTorch combination, Python dependency lock, or external model repository commit. A successful build on one machine is not evidence that another environment is equivalent.
3. **The checked-in defaults are not the complete experiment matrix.** The detector's mode, checkpoint, sample count, and synthetic occlusion parameter are configurable through environment variables, but there is no benchmark runner that sweeps the paper's conditions, methods, and seeds. In addition, `ac_gom_dataset_generator.py` explicitly uses the no-dropout grasp filter and does not invoke its LCB metric helper; it must not be treated as an UNCLE-Grasp benchmark run.
4. **The AC-GOM collector cannot calculate all headline metrics.** Its CSV rows represent candidate-grasp executions, not one row for every target. Targets with no selected grasp/abstention are skipped, and rows lack a complete benchmark condition/method/trial manifest. These CSVs cannot establish attempt rate or the overall-success denominator; their row-level success fraction is not the paper's success-over-attempted metric.
5. **The evaluator has no paper data to evaluate.** `scripts/summarize_paper_results.py` validates a complete target-level table and computes the three basic rates using an explicit per-trial mean/sample-SD convention. No such complete paper trial table is included, and the exact paper aggregation/plot definitions still need to be confirmed against the authoritative protocol.
6. **Hardware results require the physical setup.** The robot workflow requires the Unitree Z1, RealSense camera, calibration, network/controller configuration, and the real-leaf conditions. Simulation cannot reproduce those physical results.

The currently observed workstation's Isaac Sim 6.0.0-rc.59 launcher reported a
Python 3.12 versus ROS Humble system-`rclpy` Python 3.10 extension mismatch.
See [REFERENCE_ENVIRONMENT.md](REFERENCE_ENVIRONMENT.md); bridge connectivity
must be verified on a supported pairing before any simulator trial is counted.

## Current-checkout collection and diagnostic summary

After following the [main setup guide](../README.md#setup) and the [simulation guide](../sim_exp_instr.md), a short collection run can be used to check that the pipeline and CSV writer work. It is a smoke test, not the paper's trial schedule:

```bash
source /opt/ros/humble/setup.bash
export UNCERTAINTY_GRASPING_ROOT=/path/to/Uncertainty_aware_grasping
export UNCLE_CONTENT_ROOT=/path/to/content
export ISAACSIM_ROOT=/path/to/isaacsim

python3 scripts/check_reproduction_assets.py
python3 scripts/verify_asset_checksums.py

./run_ac_gom_dataset.sh \
  --with-sim --headless --with-move-group \
  --enable-neighbor-monitor \
  --sim-startup-sec 300 \
  --scene-runs 1 \
  --max-strawberries 1 \
  --max-grasps-per-strawberry 5 \
  --output-dir results/ac_gom_smoke \
  --output-prefix smoke
```

Summarize the resulting CSV with:

```bash
python3 scripts/summarize_ac_gom.py results/ac_gom_smoke/smoke_*.csv
```

The utility reports counts and fractions over the recorded grasp rows (including planning, execution, collision, and failure-reason counts where available). Its output is a collection diagnostic only; it deliberately does not label these values as paper benchmark metrics. This runner does not exercise the LCB attempt/abstain policy.

## Paper protocol schedule and runtime settings

The protocol summary in [`experiment_protocol_v3.json`](experiment_protocol_v3.json)
records the six ablations, five synthetic leaf parameters and reported empirical
point-removal rates, trial/target counts, metrics, and paper thresholds. Generate
a blank target schedule with:

```bash
python3 scripts/generate_benchmark_template.py results/paper_targets_blank.csv --seed 0
```

This writes 1,860 blank rows (1,500 simulation and 360 physical) from the v3
protocol. Fill it only from observed trials; never treat the generated schedule
as measurements. The published paper does not disclose per-trial test seeds, so
the seed option is a reproducible setting for new experiments, not evidence that
the original trials can be exactly rerun.

For new UNCLE-Grasp runs, the detector defaults to 20 single-forward MC samples
(the pointwise variability is computed across those K completions), 0.1 dropout
in the checkpoint architecture, and simulation uncertainty thresholds of 0.01.
Set `UNCLE_DOMAIN=physical` to use the paper's 0.0037 global/local thresholds.
Use `UNCLE_RANDOM_SEED` (default 0) to seed Python, NumPy, and PyTorch. The paper's
seed 1748 is the completion-training seed, not a disclosed test-trial seed. The alpha and risk
coefficient are controlled by `UNCLE_LEAF_COVERAGE` (0.0 through 0.4) and its
paper mapping. The detector method presets are selected by these variables:

| Paper method | `UNCLE_GRASP_SELECTION_MODE` | `UNCLE_USE_COMPLETION` | `UNCLE_USE_GRASPNET` |
| --- | --- | --- | --- |
| CGNet (Partial) | `baseline` | `false` | `true` |
| CGNet+Geom (Partial) | `no_dropout` | `false` | `true` |
| Centroid (Completed) | `baseline` | `true` | `false` |
| CGNet (Completed) | `baseline` | `true` | `true` |
| CGNet+Geom (Completed) | `no_dropout` | `true` | `true` |
| UNCLE-Grasp | `dropout` | `true` | `true` |

Set these variables in the detector terminal before launching `run_detection.sh`.
They configure the detector service, but do not cause the AC-GOM collector to
evaluate those methods or write target-level benchmark logs. Each AC-GOM run automatically writes an environment/asset manifest
beside its CSV; set `UNCLE_HASH_ASSETS=1` to include SHA-256 checksums (hashing
the very large scene file takes time).

For a complete one-row-per-target log, use the output of
`generate_benchmark_template.py` and record every target, including missed
detections and abstentions. Required fields are
`setting`, `condition`, `method`, `trial_id`, `target_id`, `attempted`, and
`success`; use 0/1 flags, and never omit unattempted targets. Then run:

```bash
python3 scripts/summarize_paper_results.py results/benchmark_targets.csv
```

For a complete trial, pass the generated schedule to verify that no target rows
were silently dropped or added:

```bash
python3 scripts/summarize_paper_results.py \
  results/benchmark_targets.csv \
  --schedule results/paper_targets_blank.csv
```

The evaluator emits one row per setting/condition/method, with mean and sample
standard deviation of the per-trial rates. Unit tests cover the rate and
validation behavior. It cannot reconstruct missing rows, classify an outcome,
or verify a condition label for you.

## Required additions for a reproducible release

Before claiming exact reproduction, publish or link to a versioned release containing:

- The authoritative benchmark protocol: condition labels and numerical occlusion levels, model/ablation configurations, trial counts, seeds/randomization, reset procedure, success and attempt definitions, and exclusions.
- A machine-readable run manifest recording repository commits, configuration values, scene and model checkpoint identifiers/checksums, software/GPU versions, and trial/condition/method identifiers.
- Legal download instructions and checksums for the Isaac scene and dependencies, PointAttN and Contact-GraspNet checkpoints, and all other required assets; pin external source repositories to commits.
- A supported environment specification (container or lock files) for ROS, Python, CUDA, PyTorch, Isaac Sim, and model dependencies, plus clean-machine validation steps.
- Per-target records for every evaluated target, including condition, method, trial, whether it was detected, whether the method attempted it or abstained, execution outcome, and reason. Define the metric denominators explicitly so the evaluator can compute success-over-attempted, attempt rate, and overall success consistently.
- Connect the target-level logger to the actual perception/decision/execution path so the schema is populated automatically and consistently, rather than transcribed after a run.
- The complete raw trial records and a tested evaluator that regenerates the paper tables/plots, including the paper's exact aggregation and standard-deviation conventions.

The project should treat the above as release blockers for exact quantitative reproduction. Until supplied, describe this checkout as code for running/collecting the system rather than a turnkey reproduction of the published numbers.
