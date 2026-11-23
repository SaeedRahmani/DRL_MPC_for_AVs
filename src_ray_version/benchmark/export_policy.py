"""Write a single-file policy from an RLlib PPO checkpoint and check that it gives the same actions.

This is the only module of the package that needs Ray and Torch. Use the
training environment (``src_ray_version/requirements.txt``) to run it::

    python -m benchmark.export_policy --checkpoint <trial>/checkpoint_000011 \
        --output benchmark/artifacts/mpcrl_policy.npz --description "what this checkpoint is"

The exported file holds the policy network only (no value network, no
optimizer state). ``benchmark.policies.load`` reads it with NumPy alone.

Checks before the file is accepted:

1. On random observations, the exported network and
   ``Policy.compute_single_action(observation, explore=False)`` agree within ``--tolerance``.
2. In seeded episodes driven by the RLlib policy, the exported network gives
   the same action at every step, within the same tolerance.

Both checks compare actions after the limit to [-1, 1]. RLlib returns the mean
of the action distribution without that limit, so its action can be outside
the action space for an unusual observation. The environment limits the
reference speed to 0..15 m/s, which has the same effect as the limit on the
action. The exported policy applies the limit itself, so its output is always
inside the declared action space.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

import benchmark  # noqa: F401
from benchmark import eval_env, policies
from benchmark.evaluate import rollout, sha256_file


class _RllibPolicy:
    """The RLlib policy in the benchmark interface, and a record of what it saw and did."""

    def __init__(self, policy):
        self._policy = policy
        self.observations: list[np.ndarray] = []
        self.actions: list[np.ndarray] = []

    def reset(self) -> None:
        pass

    def act(self, observation) -> np.ndarray:
        action = np.asarray(self._policy.compute_single_action(observation, explore=False)[0], dtype=np.float32).reshape(-1)
        self.observations.append(np.asarray(observation, dtype=np.float32).copy())
        self.actions.append(action.copy())
        return action


def load_rllib_policy(checkpoint: str):
    from ray.rllib.policy.policy import Policy

    policy = Policy.from_checkpoint(checkpoint)
    if isinstance(policy, dict):
        policy = policy["default_policy"]
    return policy


def extract_network(policy) -> tuple[list[np.ndarray], list[np.ndarray], str]:
    """Return the weights, biases and activation of the policy network, or raise."""
    model = policy.config.get("model", {})
    problems = []
    if model.get("custom_model"):
        problems.append("a custom model")
    if model.get("use_lstm") or model.get("use_attention"):
        problems.append("a recurrent or attention model")
    if model.get("free_log_std"):
        problems.append("free_log_std")
    if model.get("post_fcnet_hiddens"):
        problems.append("post_fcnet_hiddens")
    if model.get("no_final_linear"):
        problems.append("no_final_linear")
    if policy.config.get("observation_filter", "NoFilter") != "NoFilter":
        problems.append(f"observation filter {policy.config.get('observation_filter')}")
    if tuple(policy.observation_space.shape) != (policies.OBSERVATION_SIZE,):
        problems.append(f"observation shape {policy.observation_space.shape}")
    if tuple(policy.action_space.shape) != (policies.ACTION_SIZE,):
        problems.append(f"action shape {policy.action_space.shape}")
    if problems:
        raise ValueError("This exporter supports a plain fully connected PPO policy. Found: " + ", ".join(problems))

    state = policy.get_weights()
    hidden = sorted({int(match.group(1)) for key in state
                     if (match := re.fullmatch(r"_hidden_layers\.(\d+)\._model\.0\.weight", key))})
    if not hidden or "_logits._model.0.weight" not in state:
        raise ValueError(f"Unexpected network parameter names: {sorted(state)[:8]} ...")
    weights = [state[f"_hidden_layers.{i}._model.0.weight"] for i in hidden] + [state["_logits._model.0.weight"]]
    biases = [state[f"_hidden_layers.{i}._model.0.bias"] for i in hidden] + [state["_logits._model.0.bias"]]
    expected = list(model.get("fcnet_hiddens", []))
    if [w.shape[0] for w in weights[:-1]] != expected:
        raise ValueError(f"Hidden layer sizes {[w.shape[0] for w in weights[:-1]]} differ from the configuration {expected}.")
    return weights, biases, str(model.get("fcnet_activation", "tanh"))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Export an RLlib PPO checkpoint to a single policy file.")
    parser.add_argument("--checkpoint", required=True, help="RLlib checkpoint directory")
    parser.add_argument("--output", required=True, help="policy file to write (.npz)")
    parser.add_argument("--description", required=True, help="what this policy is and where it came from")
    parser.add_argument("--tolerance", type=float, default=1e-5, help="largest accepted action difference")
    parser.add_argument("--random-observations", type=int, default=2000)
    parser.add_argument("--episode-seeds", default="0,1,2", help="seeds of the comparison episodes")
    parser.add_argument("--level", default="L3", choices=list(eval_env.LEVELS))
    parser.add_argument("--report", help="write the check results as JSON")
    args = parser.parse_args(argv)

    rllib_policy = load_rllib_policy(args.checkpoint)
    weights, biases, activation = extract_network(rllib_policy)
    exported = policies.MLPPolicy(weights, biases, activation, args.description)

    def limited(action) -> np.ndarray:
        """The action as the environment uses it."""
        return np.clip(np.asarray(action, dtype=np.float32).reshape(-1), -1.0, 1.0)

    # 1. Random observations, in the range of the normalised features and beyond it.
    rng = np.random.default_rng(0)
    worst_random, outside_action_space = 0.0, 0
    for index in range(args.random_observations):
        scale = (0.5, 1.0, 3.0)[index % 3]
        observation = (rng.normal(size=policies.OBSERVATION_SIZE) * scale).astype(np.float32)
        reference = np.asarray(rllib_policy.compute_single_action(observation, explore=False)[0], dtype=np.float32).reshape(-1)
        outside_action_space += int(np.any(np.abs(reference) > 1.0))
        worst_random = max(worst_random, float(np.max(np.abs(exported.act(observation) - limited(reference)))))

    # 2. Seeded episodes driven by the RLlib policy.
    import gymnasium as gym
    episodes, worst_episode = [], 0.0
    for seed in [int(s) for s in args.episode_seeds.split(",") if s.strip()]:
        recorder = _RllibPolicy(rllib_policy)
        env = gym.make(eval_env.REFSPEED_ENV_ID, level=args.level)
        try:
            driven = rollout(env, recorder, seed)
        finally:
            env.close()
        difference = max(float(np.max(np.abs(exported.act(o) - limited(a))))
                         for o, a in zip(recorder.observations, recorder.actions))
        outside = sum(int(np.any(np.abs(a) > 1.0)) for a in recorder.actions)
        worst_episode = max(worst_episode, difference)
        env = gym.make(eval_env.REFSPEED_ENV_ID, level=args.level)
        try:
            repeated = rollout(env, exported, seed)
        finally:
            env.close()
        episodes.append({"seed": seed, "steps": driven["steps"], "outcome": driven["infos"][-1]["outcome"],
                         "max_action_difference": difference, "rllib_actions_outside_action_space": outside,
                         "exported_outcome": repeated["infos"][-1]["outcome"], "exported_steps": repeated["steps"],
                         "identical_trajectory": driven["trace_sha256"] == repeated["trace_sha256"]})

    worst = max(worst_random, worst_episode)
    report = {
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "layers": [policies.OBSERVATION_SIZE] + [int(w.shape[0]) for w in weights],
        "activation": activation,
        "compared": "actions after the limit to [-1, 1], as the environment uses them",
        "random_observations": args.random_observations,
        "rllib_actions_outside_action_space_random": outside_action_space,
        "max_action_difference_random": worst_random,
        "max_action_difference_episodes": worst_episode,
        "tolerance": args.tolerance,
        "episodes": episodes,
        "level": args.level,
    }
    print(json.dumps(report, indent=1))
    if not worst <= args.tolerance:
        print(f"REFUSED: the largest action difference {worst:.3g} is above the tolerance {args.tolerance:g}.", file=sys.stderr)
        return 1
    output = policies.save_mlp(args.output, weights, biases, activation, args.description)
    policies.load(output)  # the written file must load
    report.update(output=str(output), sha256=sha256_file(output), bytes=output.stat().st_size)
    print(f"wrote {output}  sha256 {report['sha256']}  ({report['bytes']} bytes)")
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(json.dumps(report, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
