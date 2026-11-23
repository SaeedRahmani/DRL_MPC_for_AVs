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
other vehicles do not yield. A fixed MPC tracks a fixed reference path. **The policy under test sets
the reference speed of that MPC, ten times per second.** The score is the fraction of seeded episodes
in which the ego vehicle arrives without a collision.

| Item | Value |
|---|---|
| Environment ID | `mpcrl-intersection-refspeed-eval-v0` (register it with `import benchmark.eval_env`) |
| Arguments | `level`: `"L1"`, `"L2"`, `"L3"` (default) or `"L4"` |
| Observation | 86 `float32` values, see below |
| Action | 1 `float32` in [-1, 1]. Reference speed = (action + 1) / 2 x 15 m/s, limited to 0..15 m/s |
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
policy = load("benchmark/artifacts/constant_10mps.npz")
policy.reset()                     # at the start of an episode
action = policy.act(observation)   # 86 floats -> array of 1 float in [-1, 1]
```

| File in `src_ray_version/benchmark/artifacts/` | What it is |
|---|---|
| `constant_10mps.npz` | Always commands 10 m/s, the nominal speed of the pure MPC controller. No learning. |
| `mpcrl_retrained_ckpt11.npz` | PPO policy (86-512-256 tanh network), retrained in September 2026 with the hyper-parameters of the paper. **It is not the checkpoint behind the tables of the paper.** |

`python -m benchmark.export_policy` writes such a file from an RLlib PPO checkpoint. It refuses to
write the file unless the exported network gives the same actions as RLlib. That step needs Ray and
Torch. Nothing else in this package does.

To write your own file, see `save_mlp` and `save_constant` in `benchmark/policies.py`. A different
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

python -m benchmark.evaluate --method policy --artifact benchmark/artifacts/constant_10mps.npz \
    --level L3 --seeds 0-999 --workers 8 --output outputs/constant10_L3.json
```

The last line of the output states the success rate with a 95% Wilson interval. The JSON file holds
one record per seed, the Git commit, the package versions, and a SHA-256 of each trajectory.

`--method mpc` runs the pure MPC controller of the paper in `mpc-intersection-eval-v0`. That
environment ignores the action. It exists to reproduce the pure MPC baseline, not to score policies.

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

Not checked: identical trajectories on another CPU type or operating system.

## Differences from the evaluation in the paper

The evaluation scripts in `src_ray_version/evals/` differ from this protocol in three ways. Compare
numbers with that in mind.

1. **No seed.** They call `env.reset()` without a seed. A run cannot be repeated.
2. **131 steps, not 130.** The training environments add 0.1 s to a float per step and stop when it
   reaches 13 s. After 130 steps the sum is 12.99999999999997, so the limit applies at step 131.
3. **One environment object for all episodes.** The MPC keeps its last solution as a warm start, and
   the pure MPC environment keeps its collision memory. `reset()` clears neither. An episode then
   depends on the episode before it. In a test with six seeds at L3, five of six trajectories changed
   in the reference-speed environment and one of six in the pure MPC environment. No outcome changed
   in that small test.

This protocol uses a new simulator instance for every episode, which removes the third effect.

## Reference results

Traffic level L3, seeds 0 to 99, measured with `benchmark.evaluate` at commit `03113fc`. The result
files, with one record per seed, are in `src_ray_version/benchmark/results/L3_seeds_0-99/`.

| Controller | Success | 95% interval | Collision | Timeout | Off-road |
|---|---|---|---|---|---|
| Pure MPC (`--method mpc`) | 54.0% | 44.3% to 63.4% | 45.0% | 1.0% | 0.0% |
| `constant_10mps.npz` | 54.0% | 44.3% to 63.4% | 45.0% | 1.0% | 0.0% |
| `mpcrl_retrained_ckpt11.npz` | 59.0% | 49.2% to 68.1% | 40.0% | 1.0% | 0.0% |

Read these numbers with care.

- **One hundred episodes give an interval of about 10 points on each side.** The table shows that the
  harness works. It does not rank the controllers. An evaluation with 1,000 seeds per level is not
  done yet.
- **Seeds 0 to 99 were used to select checkpoint 11** from 49 checkpoints in September 2026. The score
  of that policy on these seeds is biased upward.
- `constant_10mps.npz` and pure MPC had the same outcome for all 100 seeds. Their trajectories are not
  identical.
- On the same seeds, the MPC-RL policy succeeded in 7 episodes in which pure MPC failed, and failed in
  2 in which pure MPC succeeded (exact McNemar test, p = 0.18).
- A second run of the three evaluations gave the same trajectory for every seed.
- The paper reports 62.8% for pure MPC and 67.3% for MPC-RL at this traffic level. Those numbers come
  from 1,000 episodes without seeds, from another checkpoint, and from the evaluation scripts
  described above. They were not reproduced here.

## Limits

- **Any exit lane counts as arrival.** `has_arrived` does not test the destination. In this benchmark
  the MPC follows a fixed left-turn path, so the policy cannot choose another exit. A benchmark in
  which the policy steers must test the destination.
- **The pure MPC controller and the end-to-end PPO baseline of the paper are not policies in this
  interface.** `constant_10mps.npz` is the nearest equivalent of pure MPC here. It is close to, but
  not identical with, `--method mpc`.
- **The policy runs in the same process as the simulator.** It could read hidden state or change the
  environment. The evaluation seeds are visible. This protocol is for trusted use. It is not a
  blind test.
- **One traffic level per evaluation.** A score for several levels needs one evaluation per level.
