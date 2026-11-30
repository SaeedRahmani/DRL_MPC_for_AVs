"""Evaluation environments: a reported episode outcome, a fixed horizon, clean state.

Three properties are added on top of the training environments. The environment
physics, the MPC and the collision-avoidance rule are not changed.

1. ``info["success"]`` is a boolean on every step, and ``info["outcome"]`` names
   the result on the last step. The training environments do not report arrival
   in ``info``.
2. The episode ends after exactly ``MAX_EPISODE_STEPS`` control steps. The
   training environments compare an accumulated float time with the 13 s limit,
   and that test first passes at step 131.
3. Every ``reset`` uses a new simulator instance. The MPC keeps its last
   solution as a warm start, and the pure MPC environment keeps its collision
   memory. Neither is cleared by ``reset`` in the training environments, so a
   reused instance makes an episode depend on the episode before it.

Use the traffic level names of this module (L1 to L4). The numbers are the
definition; the repository and the paper use other names for them.
"""
from __future__ import annotations

import gymnasium as gym

import benchmark  # noqa: F401  (must come before any simulator import)

# Initial vehicle count and spawn probability per control step.
LEVELS = {
    "L1": {"initial_vehicle_count": 2, "spawn_probability": 0.1},
    "L2": {"initial_vehicle_count": 5, "spawn_probability": 0.3},
    "L3": {"initial_vehicle_count": 10, "spawn_probability": 0.6},
    "L4": {"initial_vehicle_count": 15, "spawn_probability": 0.9},
}
# Names used elsewhere for the same numbers. For reading old results only.
LEVEL_ALIASES = {
    "L1": {"paper": "Easy", "batch_eval": "very_easy", "experiment1": None},
    "L2": {"paper": "Moderate", "batch_eval": "easy", "experiment1": "Easy"},
    "L3": {"paper": "Hard", "batch_eval": "moderate", "experiment1": "Medium"},
    "L4": {"paper": None, "batch_eval": "hard", "experiment1": "Hard"},
}

CONTROL_HZ = 10
MAX_EPISODE_STEPS = 130  # 13 s at 10 Hz

# The policy sets the desired speed of the MPC (ref_speed in the environment code).
# This is the benchmark interface: pure MPC with a fixed desired speed, and MPC-RL.
REFSPEED_ENV_ID = "mpcrl-intersection-refspeed-eval-v0"
# The pure MPC environment of the paper: desired speed 10 m/s, the action is ignored.
PURE_MPC_ENV_ID = "mpc-intersection-eval-v0"

BASE_ENV_IDS = {
    REFSPEED_ENV_ID: "intersection-mpcrl-refspeed-manual",
    PURE_MPC_ENV_ID: "intersection-mpc-manual",
}

OUTCOMES = ("success", "collision", "off_road", "timeout")


class EvalEpisode(gym.Wrapper):
    """One seeded evaluation episode per ``reset`` call."""

    def __init__(self, base_env_id: str, level: str = "L3", render_mode: str | None = None):
        if level not in LEVELS:
            raise ValueError(f"Unknown traffic level {level!r}. Use one of {', '.join(LEVELS)}.")
        self.base_env_id = base_env_id
        self.level = level
        self._render_mode = render_mode
        self._pristine = True
        self._steps = 0
        self._outcome: str | None = None
        self._started = False
        super().__init__(self._build())

    def _build(self) -> gym.Env:
        # The passive checker is off for the inner environment only. It would repeat
        # the same space warnings for every new instance.
        return gym.make(self.base_env_id, render_mode=self._render_mode,
                        config=dict(LEVELS[self.level]), disable_env_checker=True)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if seed is None:
            raise ValueError("An evaluation episode needs an explicit seed: reset(seed=<int>).")
        if options:
            # options["config"] can change the traffic level and the time limit.
            raise ValueError("Reset options are not accepted. The traffic level is fixed at creation.")
        if not self._pristine:
            self.env.close()
            self.env = self._build()
        self._pristine = False
        observation, info = self.env.reset(seed=int(seed))
        base = self.env.unwrapped
        pinned = {**LEVELS[self.level], "duration": MAX_EPISODE_STEPS / CONTROL_HZ, "policy_frequency": CONTROL_HZ}
        changed = {key: base.config.get(key) for key, value in pinned.items() if base.config.get(key) != value}
        if changed:
            raise RuntimeError(f"The environment configuration differs from level {self.level}: {changed}")
        self._steps, self._outcome, self._started = 0, None, True
        info = dict(info)
        info.update(success=False, outcome=None, episode_steps=0, level=self.level, seed=int(seed))
        return observation, info

    def step(self, action):
        if not self._started:
            raise RuntimeError("Call reset(seed=<int>) before step.")
        if self._outcome is not None:
            raise RuntimeError("The episode has ended. Call reset(seed=<int>) for the next one.")
        observation, reward, terminated, truncated, info = self.env.step(action)
        self._steps += 1
        base = self.env.unwrapped
        ego = base.controlled_vehicles[0]
        crashed = bool(ego.crashed)
        arrived = bool(base.has_arrived(ego))
        on_road = bool(ego.on_road)
        if not terminated and self._steps >= MAX_EPISODE_STEPS:
            truncated = True
        if terminated or truncated:
            # Same order as the evaluation scripts of the paper.
            self._outcome = ("collision" if crashed else "success" if arrived
                             else "off_road" if not on_road else "timeout")
        info = dict(info)
        info.update(success=bool(arrived and not crashed), outcome=self._outcome, episode_steps=self._steps,
                    arrived=arrived, crashed=crashed, on_road=on_road)
        return observation, reward, bool(terminated), bool(truncated), info


def make_refspeed_eval(level: str = "L3", render_mode: str | None = None) -> gym.Env:
    return EvalEpisode(BASE_ENV_IDS[REFSPEED_ENV_ID], level=level, render_mode=render_mode)


def make_pure_mpc_eval(level: str = "L3", render_mode: str | None = None) -> gym.Env:
    return EvalEpisode(BASE_ENV_IDS[PURE_MPC_ENV_ID], level=level, render_mode=render_mode)


def _register() -> None:
    for env_id, entry_point in ((REFSPEED_ENV_ID, "benchmark.eval_env:make_refspeed_eval"),
                                (PURE_MPC_ENV_ID, "benchmark.eval_env:make_pure_mpc_eval")):
        if env_id not in gym.registry:
            gym.register(id=env_id, entry_point=entry_point, max_episode_steps=MAX_EPISODE_STEPS)


_register()
