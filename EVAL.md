# Evaluation protocol

This file defines how a controller for the unsignalized-intersection task is scored, and how to
repeat a score. The code is in `src_ray_version/benchmark/`. It adds an evaluation layer around the
environments of the paper ([arXiv:2604.13891](https://arxiv.org/abs/2604.13891)). It does not change
the environment physics, the MPC, the collision-avoidance rule, or the training code.

## The problem

Drive an automated vehicle through dense, unsignalized, multi-agent traffic safely and without excess
caution, and keep that performance in conditions that were not seen in training.

## The benchmark (version 0)

The ego vehicle makes an unprotected left turn (south to west) through a four-way intersection. The
other vehicles do not yield. A fixed MPC tracks a fixed reference path at a desired speed. Its
collision-avoidance rule lowers that speed when it predicts a conflict. **The policy under test sets
the desired speed of that MPC, ten times per second.** The score is the fraction of seeded episodes
in which the ego vehicle arrives without a collision.

Two kinds of controller use this interface. Both have the same MPC and the same collision-avoidance
rule. They differ only in what sets the desired speed.

| Controller | What sets the desired speed |
|---|---|
| Pure MPC | One fixed value. Nothing is learned. The paper uses 10 m/s. The maximum is 15 m/s. |
| MPC-RL | A learned policy changes the value at every control step, from the observation. |

In the environment code the desired speed is the reference speed (`ref_speed`).

| Item | Value |
|---|---|
| Environment ID | `mpcrl-intersection-refspeed-eval-v0` (register it with `import benchmark.eval_env`) |
| Arguments | `level`: `"L1"`, `"L2"`, `"L3"` (default) or `"L4"` |
| Observation | 86 `float32` values, see below |
| Action | 1 `float32` in [-1, 1]. Desired speed = (action + 1) / 2 x 15 m/s, limited to 0..15 m/s |
| Control rate | 10 Hz (simulation at 30 Hz) |
| Episode end | collision, arrival, or exactly 130 control steps (13 s) |
| Metric | success rate = successes / episodes |
| Success | `info["success"]` is `True`: the ego vehicle is on an exit lane, at least 25 m along it, and has not collided |
| Seed | `env.reset(seed=<int>)`. A reset without a seed is refused |

### Observation

Values 0 to 79 are 10 vehicles x 8 features: `presence, x, y, vx, vy, heading, sin_h, cos_h`, in
absolute coordinates. The ego vehicle is first. Up to 9 other vehicles follow, ordered by longitudinal
distance along the ego lane. Vehicles far behind the ego vehicle are not included. A row without a
vehicle is zero before scaling. Each feature is then scaled to about [-1, 1] with fixed ranges
(presence 0..1, position +-100 m, velocity +-20 m/s, heading +-pi).

Values 80 to 85 describe the MPC state: ego speed / 15, progress along the reference path, distance to
the nearest vehicle / 30 m (at most 1), distance along the path to the nearest predicted conflict
point (1 if there is none), number of visible vehicles / 9, and remaining time / 13 s.

The code is `IntersectionMpcrlSpeedsEnv_manual._augment_obs` in
`src_ray_version/highway-env/highway_env/envs/intersection_mpcrl_speeds_env.py`.

### Traffic levels

Use the level names of this file. The numbers are the definition. Three older naming schemes exist
for the same numbers, and two of them use "Easy" and "Hard" for different levels.

| Level | Initial vehicles | Spawn probability per step | Paper | `evals/batch_eval*.py` | `evals/experiment1_*.py` |
|---|---|---|---|---|---|
| L1 | 2 | 0.1 | Easy | `very_easy` | not used |
| L2 | 5 | 0.3 | Moderate | `easy` | Easy |
| L3 | 10 | 0.6 | Hard (training level) | `moderate` | Medium |
| L4 | 15 | 0.9 | not in the paper | `hard` | Hard |

### Outcomes

Each episode ends with one outcome in `info["outcome"]`. The order of the tests is the order of the
evaluation scripts of the paper.

1. `collision`: the ego vehicle crashed.
2. `success`: the ego vehicle arrived (see above).
3. `off_road`: the ego vehicle was not on a road at the end.
4. `timeout`: 130 steps passed without one of the above.

## Policy files

A policy is one NumPy `.npz` file in the format `mpcrl-refspeed-policy-v1`. It contains no pickled
objects, so loading it cannot run code. It needs only NumPy.

```python
from benchmark.policies import load
policy = load("benchmark/artifacts/pure_mpc_15mps.npz")
policy.reset()                     # at the start of an episode
action = policy.act(observation)   # 86 floats -> array of 1 float in [-1, 1]
```

| File in `src_ray_version/benchmark/artifacts/` | What it is |
|---|---|
| `pure_mpc_10mps.npz` | Pure MPC with the desired speed fixed at 10 m/s, the value of the paper. No learning. |
| `pure_mpc_15mps.npz` | Pure MPC with the desired speed fixed at 15 m/s, the maximum. No learning. **The best controller found so far: the score to beat.** |
| `mpcrl_retrained_ckpt11.npz` | MPC-RL. A PPO policy (86-512-256 tanh network) sets the desired speed at every step. Retrained in September 2026 with the hyper-parameters of the paper; checkpoint 11, after about 0.45 million training steps. **It is not the checkpoint behind the tables of the paper.** |

`python -m benchmark.policies fixed-speed --speed 12.5 --output my_file.npz` writes a pure MPC file
for another desired speed.

`python -m benchmark.export_policy` writes such a file from an RLlib PPO checkpoint. It refuses to
write the file unless the exported network gives the same actions as RLlib. That step needs Ray and
Torch. Nothing else in this package does.

To write your own file, see `save_mlp` and `save_fixed_speed` in `benchmark/policies.py`. A different
loader is possible: any `module:function` that takes the file path and returns an object with
`act(observation)`.

## Run an evaluation

Use Python 3.11. Install the pinned packages. The simulator is not a PyPI package: it is imported
from this checkout.

```sh
cd src_ray_version
python3.11 -m venv .venv && . .venv/bin/activate
pip install --only-binary :all: --require-hashes -r benchmark/requirements.lock

python -m benchmark.selfcheck          # optional, about 5 minutes: checks the properties listed below

python -m benchmark.evaluate --method policy --artifact benchmark/artifacts/pure_mpc_15mps.npz \
    --level L3 --seeds 0-999 --workers 8 --output outputs/pure_mpc_15mps_L3.json
```

The last line of the output states the success rate with a 95% Wilson interval. The JSON file holds
one record per seed, the Git commit, the package versions, and a SHA-256 of each trajectory.

`--method mpc` runs the pure MPC environment of the paper, `mpc-intersection-eval-v0`, with its
desired speed of 10 m/s. That environment ignores the action. It exists to reproduce the pure MPC
numbers of the paper, not to score policy files.

Do not set `PYTHONPATH`. `import benchmark` puts this checkout first and stops with an error if
`highway_env` or `utils` would come from another installation.

**Network file systems.** On a cluster file system, the first import of the packages can take minutes
per Python process. Create the virtual environment on a local disk.

### With AutoKaggle Lite

The packaged `gym_adapter:evaluate` works without an extra adapter. Run `run.py` from
`src_ray_version`, with `code_directory` set to `src_ray_version`.

| Contract or manifest field | Value |
|---|---|
| `adapter_entrypoint` | `gym_adapter:evaluate` |
| `env_id` | `mpcrl-intersection-refspeed-eval-v0` |
| `environment_imports` | `["benchmark.eval_env"]` |
| `environment_kwargs` | `{"level": "L3"}` |
| `success_key` | `success` |
| `seed_method` | `reset` |
| `metric`, `failure_policy` | `success_rate`, `zero` |
| `horizon_policy`, `max_steps` | `fixed_horizon`, `130` |
| `artifact_type` | `policy` |
| `policy_loader` (manifest) | `benchmark.policies:load` |
| `dependencies_path` (manifest) | `benchmark/requirements.lock` |

## What was checked

`python -m benchmark.selfcheck` tests these statements. All passed on the commit that added this file.

- **Same seed, same episode.** Two runs of a seed give identical trajectories, bit for bit.
- **No dependence on order.** The episode of a seed does not depend on the episodes before it.
- **No dependence on thread count.** One and four numeric threads give identical trajectories.
- **Fixed horizon.** An episode without arrival or collision ends after exactly 130 steps.
- **Success flag.** `info["success"]` is a Python `bool`, false until the last step, and true only for
  an arrival without collision.
- **Refused calls.** A reset without a seed, a reset with `options`, a step after the end, and an
  unknown level name raise an error.

Checked by hand, on one machine: three Python environments built separately from the pinned versions
(installed with pip from the lock file, with uv from the lock file, and together with Ray and Torch)
gave identical trajectories.

Checked by hand, on a second machine with another Intel CPU model (Xeon Gold 6248R and 6226R): the
trajectories of seeds 0 to 99 at L3 were identical for the pure MPC environment of the paper, for pure
MPC at 10 m/s as a policy file, and for `mpcrl_retrained_ckpt11.npz`.

Not checked: identical trajectories on another CPU family or operating system.

## Differences from the evaluation in the paper

The evaluation scripts in `src_ray_version/evals/` differ from this protocol in three ways. Compare
numbers with that in mind.

1. **No seed.** They call `env.reset()` without a seed. A run cannot be repeated.
2. **131 steps, not 130.** The training environments add 0.1 s to a float per step and stop when it
   reaches 13 s. After 130 steps the sum is 12.99999999999997, so the limit applies at step 131.
3. **One environment object for all episodes.** The MPC keeps its last solution as a warm start, and
   the pure MPC environment keeps its collision memory. `reset()` clears neither. An episode then
   depends on the episode before it. In a test with six seeds at L3, five of six trajectories changed
   in the desired-speed environment and one of six in the pure MPC environment. No outcome changed
   in that small test.

This protocol uses a new simulator instance for every episode, which removes the third effect.

## Reference results

Seeds 0 to 999 at each traffic level, measured with `benchmark.evaluate` at commit `eaf1f0b` on two
compute nodes of one cluster. Success rate, with the 95% Wilson interval in parentheses.

| Controller | Desired speed | L1 | L2 | L3 |
|---|---|---|---|---|
| Pure MPC, environment of the paper (`--method mpc`) | 10 m/s | 91.2% (89.3 to 92.8) | 75.1% (72.3 to 77.7) | 61.4% (58.3 to 64.4) |
| Pure MPC (`pure_mpc_10mps.npz`) | 10 m/s | 91.2% (89.3 to 92.8) | 75.1% (72.3 to 77.7) | 61.5% (58.4 to 64.5) |
| Pure MPC (`pure_mpc_15mps.npz`) | 15 m/s, the maximum | **99.0%** (98.2 to 99.5) | **82.6%** (80.1 to 84.8) | **66.4%** (63.4 to 69.3) |
| MPC-RL, retrained (`mpcrl_retrained_ckpt11.npz`) | set by the policy at every step | 91.0% (89.1 to 92.6) | 75.2% (72.4 to 77.8) | 60.7% (57.6 to 63.7) |

Pure MPC with other fixed desired speeds at L3, 1,000 seeds each:

| Desired speed | 0 m/s | 2.5 | 5 | 7.5 | 10 | 12.5 | 15 m/s |
|---|---|---|---|---|---|---|---|
| Success | 26.2% | 55.3% | 57.4% | 60.0% | 61.5% | 64.0% | 66.4% |
| Collision | 38.9% | 42.0% | 41.1% | 38.6% | 36.9% | 35.4% | 33.4% |
| Timeout | 34.9% | 2.7% | 1.5% | 1.4% | 1.6% | 0.6% | 0.2% |

Pure MPC with a desired speed of 12.5 m/s gave 97.7% at L1 and 82.3% at L2. No episode ended off the
road.

`src_ray_version/benchmark/results/seeds_0-999/` holds `summary.json` (the counts of each run) and
`outcomes.csv` (the outcome and the number of steps for each seed and run). `results/L3_seeds_0-99/`
holds complete result files for the first 100 seeds, with a SHA-256 of each trajectory. Each file
names the commit at which it was measured.

Read these numbers with care.

- **The scores to beat are those of pure MPC at the maximum desired speed: 99.0%, 82.6% and 66.4%.**
  The success rate of pure MPC rises with its desired speed, and 15 m/s gives the best controller
  found so far. It needs no learning. On the same seeds it succeeded where pure MPC at 10 m/s (in the
  environment of the paper) failed in 80, 121 and 126 episodes at L1, L2 and L3, and failed where
  that controller succeeded in 2, 46 and 76 (exact McNemar test, p < 0.001 at each level).
- **The retrained MPC-RL policy does not differ from pure MPC at 10 m/s.** Paired on the same seeds:
  p = 0.82 at L1, 1.00 at L2 and 0.57 at L3. It is an early checkpoint, after about 0.45 million
  training steps; the paper trains for 4 million. Seeds 0 to 99 were used to select checkpoint 11
  from 49 checkpoints in September 2026. On those 100 seeds it scored 59% against 54% for pure MPC.
  On seeds 100 to 999 it scored 60.9% against 62.2%. The first difference was selection on a small
  sample.
- **These numbers are not a comparison with the tables of the paper.** The protocol differs from the
  evaluation scripts of the paper (see above), and the MPC-RL policy of the paper has not been
  measured with this protocol. The policy file of this benchmark is another checkpoint, from a later
  training run.
- The two forms of pure MPC at 10 m/s, `--method mpc` and `pure_mpc_10mps.npz`, had the same outcome
  in 998, 1,000 and 996 of 1,000 seeds at L1, L2 and L3. Their trajectories are not identical.
- One thousand episodes give an interval of about 3 points on each side at L3. A difference of 1 or 2
  points between two controllers is not a result.
- At commit `eaf1f0b` the two pure MPC files had the names `constant_10mps.npz` and
  `constant_15mps.npz`. The present files have other bytes and give the same trajectories (checked on
  seeds 0 to 99 at L3).

## Limits

- **The desired speed has limited authority over the real speed.** At L3 the mean speed of the ego
  vehicle was 6.1 m/s with a desired speed of 0 m/s, and 9.7 m/s with a desired speed of 15 m/s. A
  desired speed of 0 m/s does not stop the vehicle: 26.2% of those episodes arrive. This is the
  behavior of the environments of the paper. This protocol does not change it.
- **Any exit lane counts as arrival.** `has_arrived` does not test the destination. In this benchmark
  the MPC follows a fixed left-turn path, so the policy cannot choose another exit. A benchmark in
  which the policy steers must test the destination.
- **The pure MPC environment of the paper (`--method mpc`) and the end-to-end PPO baseline of the
  paper are not policy files in this interface.** `pure_mpc_10mps.npz` is pure MPC at the same
  desired speed as a policy file. Its outcomes agree with `--method mpc` for nearly all seeds, but
  the trajectories are not identical.
- **The policy runs in the same process as the simulator.** It could read hidden state or change the
  environment. The evaluation seeds are visible. This protocol is for trusted use. It is not a
  blind test.
- **One traffic level per evaluation.** A score for several levels needs one evaluation per level.
