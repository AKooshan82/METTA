# Meta-RL Supplementary Code

This repository contains the code used for the meta-reinforcement-learning experiments. Experimental settings are configured through the command-line arguments of each training entry point.

## Repository structure

```text

.

├── clean_code/       # Meta-World experiments

├── pointmaze/        # PointMaze experiments and PointMaze-compatible baselines

├── mujoco_code/      # MuJoCo meta-RL experiments

├── tests/            # Numerical/unit checks

└── README.md

```

The three experiment folders are self-contained. Run a command from inside the corresponding folder so that its local imports resolve correctly.

- `clean_code/`: Meta-World `ML1`, `ML10`, and `ML45`.

- `pointmaze/`: Meta-World plus `POINTMAZE`, `POINTMAZE_POS`, and `POINTMAZE_WALLS`.

- `mujoco_code/`: Meta-World plus `HalfCheetahVel`.

## Environment setup

A Python environment with PyTorch is required. The core code imports the following packages:

```bash

pip install torch numpy gymnasium metaworld transformers matplotlib imageio pytest

```

For the MuJoCo benchmarks, install Gymnasium's MuJoCo dependencies as well:

```bash

pip install "gymnasium[mujoco]"

```

The PointMaze code supports a lightweight NumPy backend and an optional MJX backend. Using the MJX backend requires JAX, Brax, and MuJoCo:

```bash

pip install jax brax mujoco absl-py

```

The optional Mamba sequence-model ablation in `clean_code/` and `pointmaze/` can use the official CUDA extensions when installed:

```bash

pip install mamba-ssm causal-conv1d

```

The Mamba CUDA extensions are only needed when running the Mamba sequence-model variant. Choose package versions that are mutually compatible with the local CUDA and Python setup.

## Inspecting available arguments

All experiment configuration is available from the command line. For the main method:

```bash

python train.py --help

```

For a baseline, use its corresponding entry point, for example:

```bash

python train_rl2.py --help

python train_pearl.py --help

python train_ecet.py --help

```

Use `--help` on the relevant training entry point to inspect the available experiment and method-specific options.

## Main method

The main method is trained with `train.py`. `train_multicore.py` provides the multiprocessing version of the same Meta-World/PointMaze training interface where present.

### Meta-World

```bash

cd clean_code

python train.py \\

  --task_set ML10 \\

  --seed 1 \\

  --run_root ../runs/metaworld

```

For ML1, specify the Meta-World environment explicitly:

```bash

python train.py \\

  --task_set ML1 \\

  --env_name push-v3 \\

  --seed 1 \\

  --run_root ../runs/ml1_push

```

`ML10` and `ML45` use their benchmark task sets directly. `--env_name` is primarily relevant to `ML1`.

### PointMaze

```bash

cd pointmaze

python train.py \\

  --task_set POINTMAZE_POS \\

  --pointmaze_pos_layout rooms9 \\

  --pointmaze_backend numpy \\

  --seed 1 \\

  --run_root ../runs/pointmaze \\

  --no-eval_plot_paths

```

`POINTMAZE` is an alias for `POINTMAZE_POS`. The fixed-layout choices for `--pointmaze_pos_layout` are `rooms9`, `open9`, and `cross9`.

To use the wall-generalization benchmark:

```bash

python train.py \\

  --task_set POINTMAZE_WALLS \\

  --pointmaze_backend numpy \\

  --seed 1 \\

  --run_root ../runs/pointmaze_walls \\

  --no-eval_plot_paths

```

For wall-generalization experiments, the training and held-out test layout lists can be specified with `--pointmaze_wall_train_layouts` and `--pointmaze_wall_test_layouts`.

To hide the goal coordinates in PointMaze observations, add:

```bash

--no-pointmaze_include_goal

```

To use the optional Brax/MJX physics backend, use:

```bash

--pointmaze_backend mjx

```

### MuJoCo meta-RL

```bash

cd mujoco_code

python train.py \\

  --task_set HalfCheetahVel \\

  --seed 1 \\

  --run_root ../runs/halfcheetah_vel

```

The supported MuJoCo task sets are:

- `HalfCheetahVel`

For example:

```bash

python train.py --task_set HalfCheetahVel --seed 1 --run_root ../runs/halfcheetah_vel

```

Useful MuJoCo-specific controls include `--mujoco_num_train_tasks`, `--mujoco_num_test_tasks`, `--mujoco_max_episode_steps`, `--mujoco_action_normalization_scale`, and the task-specific reward/distribution arguments shown by `python train.py --help`.

## Main-model variants and ablations

Sequence-model and aggregation variants in `clean_code/` and `pointmaze/` are selected through command-line arguments:

| Configuration | Arguments |

| --- | --- |

| TTT-MLP | `--sequence_model ttt --ttt_layer_type mlp` |

| TTT-Linear | `--sequence_model ttt --ttt_layer_type linear` |

| TTT without online fast-weight updates | `--sequence_model ttt --disable_ttt_online_update` |

| GRU sequence model | `--sequence_model gru` |

| Mamba sequence model | `--sequence_model mamba` |

| Linear Transformer sequence model | `--sequence_model linear_transformer` |

| No cross-episode aggregation | `--aggregator_type none` |

| EMA cross-episode aggregation | `--aggregator_type ema` |

| Attention cross-episode aggregation | `--aggregator_type attn` |

| Disable the current-state projection | `--no_state_proj` |

`mujoco_code/` exposes `ttt` and `gru` through `--sequence_model`, and `ema`/`attn` through `--aggregator_type`.

The training/evaluation horizon and context behavior can also be changed directly, for example:

```bash

--trial_length 5 \\

--eval_trial_length 25 \\

--eval_report_lengths 5,25 \\

--ppo_context_episode_sample 0

```

`--ppo_context_episode_sample 0` uses all available previous episodes. A positive value samples only that many previous episodes, with the sampling rule controlled by `--context_episode_sample_mode`.

## Baselines

The baseline implementations are invoked through separate entry points. The same naming convention is used across the benchmark folders whenever that baseline is supported.

| Method | Entry point |

| --- | --- |

| AMAGO | `train_amago.py` |

| ECET | `train_ecet.py` |

| MAML-PPO | `train_maml_ppo.py` |

| PEARL | `train_pearl.py` |

| RL2 | `train_rl2.py` |

| TrMRL | `train_trmrl.py` |

| VariBAD | `train_varibad.py` |

Each baseline has its own argument parser. To reproduce a particular configuration, pass the benchmark, seed, training budget, evaluation horizon, and method-specific settings directly on the command line rather than editing the source.

### Meta-World baseline examples

Run these commands from `clean_code/`:

```bash

python train_rl2.py     --task_set ML10 --seed 1 --run_root ../runs/rl2

python train_trmrl.py   --task_set ML10 --seed 1 --run_root ../runs/trmrl

python train_ecet.py    --task_set ML10 --seed 1 --run_root ../runs/ecet

python train_pearl.py   --task_set ML10 --seed 1 --run_root ../runs/pearl

python train_maml_ppo.py --task_set ML10 --seed 1 --run_root ../runs/maml_ppo

python train_varibad.py --task_set ML10 --seed 1 --run_root ../runs/varibad

python train_amago.py   --task_set ML10 --seed 1 --run_root ../runs/amago

```

For ML1 baselines, add the desired environment, for example:

```bash

python train_rl2.py --task_set ML1 --env_name push-v3 --seed 1 --run_root ../runs/rl2_ml1_push

```

### PointMaze baseline examples

Run from `pointmaze/`:

```bash

python train_rl2.py \\

  --task_set POINTMAZE_POS \\

  --pointmaze_pos_layout rooms9 \\

  --seed 1 \\

  --run_root ../runs/pointmaze_rl2

python train_ecet.py \\

  --task_set POINTMAZE_POS \\

  --pointmaze_pos_layout rooms9 \\

  --seed 1 \\

  --run_root ../runs/pointmaze_ecet

python train_pearl.py \\

  --task_set POINTMAZE_POS \\

  --pointmaze_pos_layout rooms9 \\

  --seed 1 \\

  --run_root ../runs/pointmaze_pearl

```

The same pattern applies to `train_trmrl.py`, `train_maml_ppo.py`, `train_varibad.py`, and `train_amago.py`.

### MuJoCo baseline examples

Run from `mujoco_code/`:

```bash

python train_rl2.py      --task_set HalfCheetahVel --seed 1 --run_root ../runs/hcvel_rl2

python train_trmrl.py    --task_set HalfCheetahVel --seed 1 --run_root ../runs/hcvel_trmrl

python train_ecet.py     --task_set HalfCheetahVel --seed 1 --run_root ../runs/hcvel_ecet

python train_pearl.py    --task_set HalfCheetahVel --seed 1 --run_root ../runs/hcvel_pearl

python train_maml_ppo.py --task_set HalfCheetahVel --seed 1 --run_root ../runs/hcvel_maml

python train_varibad.py  --task_set HalfCheetahVel --seed 1 --run_root ../runs/hcvel_varibad

python train_amago.py    --task_set HalfCheetahVel --seed 1 --run_root ../runs/hcvel_amago

```

## Evaluation

The main trainer performs held-out evaluation during training. For example, evaluation controls can be passed as:

```bash

--eval_interval 5

--eval_num_tasks 100

--eval_num_trials 1

--eval_trial_length 25

--eval_report_lengths 5,25

```

Baseline runners expose their own evaluation arguments. Inspect them with:

```bash

python <baseline_entry_point>.py --help

```

Evaluation is integrated into the training entry points and is configured through their command-line arguments.

## Outputs

For the main trainer, `--run_root` selects the parent output directory and `--run_name` can optionally set the base run name. Runs are placed into incrementally numbered subdirectories so an existing run is not overwritten.

Typical main-method outputs include:

- `config.json`: resolved command-line configuration.

- `metrics.csv`: training and evaluation summary metrics.

- `eval_episode_success.csv`: per-evaluation episode/trial records.

- `rollout_task_class_metrics.csv`: rollout metrics by task class when applicable.

- `ttt_ecet_policy.pth`: final model checkpoint.

- observation/reward normalizer state when used.

Baseline runners similarly create method-specific output directories containing their metrics and checkpoints.

## Reproducibility across seeds

Use the `--seed` argument for independent runs. For a multi-seed result, invoke the same command separately for each seed while keeping all other arguments fixed. Numbered run directories prevent accidental overwriting.

Example:

```bash

python train.py --task_set ML10 --seed 1 --run_root ../runs/metaworld

python train.py --task_set ML10 --seed 2 --run_root ../runs/metaworld

python train.py --task_set ML10 --seed 3 --run_root ../runs/metaworld

```

## Notes

- No dataset download is required for Meta-World or the included procedurally defined PointMaze task sets.
