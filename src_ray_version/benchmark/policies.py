"""Single-file policies for the intersection benchmark.

A policy file is a NumPy ``.npz`` archive without pickled objects. It needs
only NumPy to load, so an evaluation does not need Ray or Torch.

Interface (the one that AutoKaggle Lite and ``benchmark.evaluate`` call)::

    policy = load("policy.npz")
    policy.reset()                  # at the start of each episode
    action = policy.act(observation)  # observation: 86 floats -> action: 1 float in [-1, 1]

The environment maps the action to the desired speed of the MPC (``ref_speed``
in the environment code): ``speed = (action + 1) / 2 * 15`` m/s, limited to
0..15 m/s. The MPC tracks that speed. Its collision-avoidance rule can lower it.

Two kinds of policy file exist:

- ``mlp``: MPC-RL. A feed-forward network sets the desired speed at every
  control step. ``benchmark.export_policy`` writes one from an RLlib PPO
  checkpoint and checks that it gives the same actions.
- ``fixed_speed``: pure MPC. The desired speed has one fixed value and nothing
  is learned. The pure MPC controller of the paper uses 10 m/s. The maximum is
  15 m/s.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

FORMAT = "mpcrl-refspeed-policy-v1"
OBSERVATION_SIZE = 86
ACTION_SIZE = 1
MAX_REF_SPEED = 15.0  # m/s, IntersectionMpcEnv_noCA.MAX_REF_SPEED
NOMINAL_MPC_SPEED = 10.0  # m/s, the desired speed of the pure MPC controller of the paper

_ACTIVATIONS = {
    "tanh": np.tanh,
    "relu": lambda x: np.maximum(x, 0.0),
    "linear": lambda x: x,
}


def speed_to_action(speed: float) -> float:
    """Action that sets ``speed`` (m/s) as the desired speed of the MPC."""
    if not 0.0 <= speed <= MAX_REF_SPEED:
        raise ValueError(f"The desired speed must be in 0..{MAX_REF_SPEED} m/s.")
    return 2.0 * speed / MAX_REF_SPEED - 1.0


def action_to_speed(action: float) -> float:
    """Desired speed (m/s) that the environment derives from ``action``."""
    return float(np.clip((float(action) + 1.0) / 2.0 * MAX_REF_SPEED, 0.0, MAX_REF_SPEED))


def _check_observation(observation) -> np.ndarray:
    x = np.asarray(observation, dtype=np.float32).reshape(-1)
    if x.shape != (OBSERVATION_SIZE,):
        raise ValueError(f"Expected {OBSERVATION_SIZE} observation values, got shape {np.shape(observation)}.")
    if not np.all(np.isfinite(x)):
        raise ValueError("The observation contains a value that is not finite.")
    return x


class FixedSpeedPolicy:
    """Pure MPC: the desired speed has one fixed value. Nothing is learned."""

    kind = "fixed_speed"

    def __init__(self, action: float, description: str = ""):
        if not -1.0 <= float(action) <= 1.0:
            raise ValueError("A fixed-speed action must be in [-1, 1].")
        self._action = np.array([float(action)], dtype=np.float32)
        self.description = description

    def reset(self) -> None:
        pass

    def act(self, observation) -> np.ndarray:
        _check_observation(observation)
        return self._action.copy()


class MLPPolicy:
    """MPC-RL: a deterministic feed-forward policy sets the desired speed at every step.

    The output is the mean action, limited to [-1, 1].
    """

    kind = "mlp"

    def __init__(self, weights, biases, activation: str = "tanh", description: str = ""):
        if activation not in _ACTIVATIONS:
            raise ValueError(f"Unsupported activation {activation!r}. Use one of {', '.join(_ACTIVATIONS)}.")
        if len(weights) != len(biases) or not weights:
            raise ValueError("A network needs one bias vector for each weight matrix.")
        self.weights = [np.asarray(w, dtype=np.float32) for w in weights]
        self.biases = [np.asarray(b, dtype=np.float32) for b in biases]
        self.activation = activation
        self.description = description
        size = OBSERVATION_SIZE
        for index, (w, b) in enumerate(zip(self.weights, self.biases)):
            if w.ndim != 2 or w.shape[1] != size or b.shape != (w.shape[0],):
                raise ValueError(f"Layer {index} has shape {w.shape} with bias {b.shape}; expected input size {size}.")
            if not (np.all(np.isfinite(w)) and np.all(np.isfinite(b))):
                raise ValueError(f"Layer {index} contains a value that is not finite.")
            size = w.shape[0]
        # A Gaussian policy head has the means first, then the log standard deviations.
        if size < ACTION_SIZE:
            raise ValueError("The output layer is smaller than the action.")

    def reset(self) -> None:
        pass

    def act(self, observation) -> np.ndarray:
        x = _check_observation(observation)
        hidden = _ACTIVATIONS[self.activation]
        for w, b in zip(self.weights[:-1], self.biases[:-1]):
            x = hidden(w @ x + b)
        mean = (self.weights[-1] @ x + self.biases[-1])[:ACTION_SIZE]
        return np.clip(mean, -1.0, 1.0).astype(np.float32)


def save_fixed_speed(path, action: float, description: str = "") -> Path:
    FixedSpeedPolicy(action)  # validates
    path = Path(path)
    np.savez(path, format=np.array(FORMAT), kind=np.array("fixed_speed"), description=np.array(description),
             action=np.array([float(action)], dtype=np.float32))
    return path


def save_mlp(path, weights, biases, activation: str = "tanh", description: str = "") -> Path:
    MLPPolicy(weights, biases, activation)  # validates
    path = Path(path)
    arrays = {"format": np.array(FORMAT), "kind": np.array("mlp"), "description": np.array(description),
              "activation": np.array(activation), "layers": np.array(len(weights), dtype=np.int64)}
    for index, (w, b) in enumerate(zip(weights, biases)):
        arrays[f"W{index}"] = np.asarray(w, dtype=np.float32)
        arrays[f"b{index}"] = np.asarray(b, dtype=np.float32)
    np.savez(path, **arrays)
    return path


def load(artifact_path):
    """Load a policy file. This is the ``policy_loader`` for AutoKaggle Lite.

    :param artifact_path: path of a ``.npz`` policy file
    :return: an object with ``act(observation)`` and ``reset()``
    """
    path = Path(artifact_path)
    if not path.is_file():
        raise FileNotFoundError(f"No policy file at {path}.")
    try:
        # allow_pickle=False: a policy file cannot run code when it is loaded.
        with np.load(path, allow_pickle=False) as data:
            content = {name: data[name] for name in data.files}
    except Exception as error:
        raise ValueError(f"{path} is not a valid policy file: {error}") from None
    if str(content.get("format", "")) != FORMAT:
        raise ValueError(f"{path} does not have the format {FORMAT}.")
    kind = str(content.get("kind", ""))
    description = str(content.get("description", ""))
    if kind in ("fixed_speed", "constant"):  # "constant" is the earlier name of this kind
        action = np.asarray(content.get("action", [])).reshape(-1)
        if action.shape != (ACTION_SIZE,):
            raise ValueError("A fixed-speed policy needs exactly one action value.")
        return FixedSpeedPolicy(float(action[0]), description)
    if kind == "mlp":
        layers = int(content.get("layers", 0))
        if not 1 <= layers <= 16 or any(f"{p}{i}" not in content for i in range(layers) for p in "Wb"):
            raise ValueError("The network layers are missing or incomplete.")
        return MLPPolicy([content[f"W{i}"] for i in range(layers)], [content[f"b{i}"] for i in range(layers)],
                         str(content.get("activation", "tanh")), description)
    raise ValueError(f"Unknown policy kind {kind!r}.")


def main(argv=None) -> int:
    """Write a pure MPC policy file (one fixed desired speed), or describe a policy file."""
    import argparse

    parser = argparse.ArgumentParser(description=main.__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fixed = commands.add_parser("fixed-speed", help="write a pure MPC policy file: the desired speed has one fixed value")
    fixed.add_argument("--speed", type=float, required=True, help=f"desired speed in m/s, 0..{MAX_REF_SPEED}")
    fixed.add_argument("--output", required=True)
    fixed.add_argument("--description", default="")
    describe = commands.add_parser("describe", help="print what a policy file contains")
    describe.add_argument("path")
    args = parser.parse_args(argv)
    if args.command == "fixed-speed":
        text = args.description or f"Pure MPC with the desired speed fixed at {args.speed:g} m/s. No learning."
        print("wrote", save_fixed_speed(args.output, speed_to_action(args.speed), text))
    else:
        policy = load(args.path)
        print(f"kind: {policy.kind}\ndescription: {policy.description}")
        if policy.kind == "fixed_speed":
            action = float(policy.act(np.zeros(OBSERVATION_SIZE, dtype=np.float32))[0])
            print(f"action: {action:.6f}  (desired speed {action_to_speed(action):.3f} m/s)")
        else:
            print("layers:", " -> ".join([str(OBSERVATION_SIZE)] + [str(w.shape[0]) for w in policy.weights]),
                  f"\nactivation: {policy.activation}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
