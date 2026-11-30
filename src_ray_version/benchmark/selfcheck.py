"""Checks that the evaluation harness does what ``EVAL.md`` states.

Run from ``src_ray_version``::

    python -m benchmark.selfcheck                      # all checks
    python -m benchmark.selfcheck --only horizon guards
    python -m benchmark.selfcheck --output selfcheck.json

A check prints PASS or FAIL. The ``carry_over`` check is a measurement of the
training environments, not a test of the harness: it prints INFO.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import gymnasium as gym
import numpy as np

import benchmark
from benchmark import eval_env, policies
from benchmark.evaluate import rollout, run_episode

RESULTS: list[dict] = []


def report(name: str, status: str, detail: str, **data) -> None:
    RESULTS.append({"check": name, "status": status, "detail": detail, **data})
    print(f"[{status:<4}] {name}: {detail}", flush=True)


def pure_mpc(speed: float) -> policies.FixedSpeedPolicy:
    """Pure MPC with the desired speed fixed at ``speed`` m/s."""
    return policies.FixedSpeedPolicy(policies.speed_to_action(speed))


def pure_mpc_file(directory: Path, speed: float) -> str:
    return str(policies.save_fixed_speed(directory / f"pure_mpc_{speed:g}mps.npz", policies.speed_to_action(speed)))


def raw_env(base_id: str, level: str) -> gym.Env:
    """A training environment at a traffic level, as the evaluation scripts of the paper build it."""
    return gym.make(base_id, config=dict(eval_env.LEVELS[level]), disable_env_checker=True)


def raw_outcome(env) -> str:
    base = env.unwrapped
    ego = base.controlled_vehicles[0]
    return "collision" if ego.crashed else "success" if base.has_arrived(ego) else "off_road" if not ego.on_road else "timeout"


# --------------------------------------------------------------------------------------


def check_determinism(directory: Path) -> None:
    """The same seed gives the same episode, bit for bit."""
    artifact = pure_mpc_file(directory, 10.0)
    cases = [("mpc", "L1", 0), ("mpc", "L3", 0), ("mpc", "L3", 1), ("policy", "L1", 0), ("policy", "L3", 0), ("policy", "L3", 1)]
    different = []
    for method, level, seed in cases:
        first = run_episode(method, level, seed, "benchmark.policies:load", artifact)
        second = run_episode(method, level, seed, "benchmark.policies:load", artifact)
        if any(first[key] != second[key] for key in ("trace_sha256", "steps", "outcome", "episode_return")):
            different.append((method, level, seed))
    report("determinism", "FAIL" if different else "PASS",
           f"{len(cases) - len(different)} of {len(cases)} repeated episodes are identical bit for bit"
           + (f"; different: {different}" if different else ""), cases=len(cases), different=different)


def check_order_independence(directory: Path) -> None:
    """One evaluation environment object gives the same episode for a seed, whatever ran before."""
    policy = pure_mpc(10.0)
    env = gym.make(eval_env.REFSPEED_ENV_ID, level="L3")
    try:
        first = {seed: rollout(env, policy, seed)["trace_sha256"] for seed in (3, 4)}
        second = {seed: rollout(env, policy, seed)["trace_sha256"] for seed in (4, 3)}
    finally:
        env.close()
    fresh = run_episode("policy", "L3", 4, "benchmark.policies:load", pure_mpc_file(directory, 10.0))["trace_sha256"]
    ok = first == second and first[4] == fresh
    report("order_independence", "PASS" if ok else "FAIL",
           "a reused evaluation environment gives the same episodes in another order and in a new process object"
           if ok else f"digests differ: {first} / {second} / fresh seed 4 {fresh}")


def check_horizon(directory: Path) -> None:
    """The training environment stops at step 131. The evaluation environment stops at step 130."""
    stop = pure_mpc(0.0)
    for seed in range(20):
        env = raw_env(eval_env.BASE_ENV_IDS[eval_env.REFSPEED_ENV_ID], "L1")
        try:
            raw = rollout(env, stop, seed, max_steps=200)
            outcome = raw_outcome(env)
        finally:
            env.close()
        if outcome == "timeout":
            break
    else:
        report("horizon", "FAIL", "no timeout episode found in 20 seeds with a stopped ego")
        return
    env = gym.make(eval_env.REFSPEED_ENV_ID, level="L1")
    try:
        checked = rollout(env, stop, seed, max_steps=200)
    finally:
        env.close()
    last = checked["infos"][-1]
    ok = (raw["steps"] == 131 and raw["truncated"] and not raw["terminated"]
          and checked["steps"] == eval_env.MAX_EPISODE_STEPS == 130 and checked["truncated"] and not checked["terminated"]
          and last["outcome"] == "timeout" and last["success"] is False
          and raw["trace"][:130] == checked["trace"][:130])
    report("horizon", "PASS" if ok else "FAIL",
           f"seed {seed}, stopped ego: training environment truncates at step {raw['steps']}, "
           f"evaluation environment at step {checked['steps']} with outcome {last['outcome']!r}; "
           f"the first 130 steps are {'identical' if raw['trace'][:130] == checked['trace'][:130] else 'DIFFERENT'}",
           seed=seed, training_env_steps=raw["steps"], eval_env_steps=checked["steps"])


def check_success_flag(directory: Path) -> None:
    """``info["success"]`` is a boolean, true only on the last step of an arrival."""
    problems, outcomes = [], {}
    cases = [(pure_mpc(10.0), "L1", seed) for seed in range(3)] + [(pure_mpc(10.0), "L3", seed) for seed in range(6)] \
        + [(pure_mpc(0.0), "L1", 0)]
    for policy, level, seed in cases:
        env = gym.make(eval_env.REFSPEED_ENV_ID, level=level)
        try:
            result = rollout(env, policy, seed)
        finally:
            env.close()
        infos = result["infos"]
        outcome = infos[-1]["outcome"]
        outcomes[outcome] = outcomes.get(outcome, 0) + 1
        if any(type(info["success"]) is not bool for info in infos):
            problems.append(f"{level}/{seed}: success is not a Python bool")
        if any(info["success"] or info["outcome"] is not None for info in infos[:-1]):
            problems.append(f"{level}/{seed}: success or outcome set before the last step")
        if infos[-1]["success"] != (outcome == "success") or outcome not in eval_env.OUTCOMES:
            problems.append(f"{level}/{seed}: success={infos[-1]['success']} with outcome {outcome}")
        if outcome == "success" and not (infos[-1]["arrived"] and not infos[-1]["crashed"] and result["terminated"]):
            problems.append(f"{level}/{seed}: success without arrival")
    report("success_flag", "FAIL" if problems else "PASS",
           f"{len(cases)} episodes, outcomes {outcomes}" + (f"; problems: {problems}" if problems else
           "; success is a bool, false until the last step, true only for an arrival without collision"),
           outcomes=outcomes, problems=problems)


def check_guards(directory: Path) -> None:
    """Calls that would make an evaluation unclear are refused."""
    problems = []
    env = gym.make(eval_env.REFSPEED_ENV_ID, level="L1")
    try:
        for label, call in (("reset without a seed", lambda: env.reset()),
                            ("reset with options", lambda: env.reset(seed=0, options={"config": {"duration": 100}}))):
            try:
                call()
                problems.append(f"{label} was accepted")
            except ValueError:
                pass
        rollout(env, pure_mpc(10.0), 0)
        try:
            env.step(np.zeros(1, dtype=np.float32))
            problems.append("step after the end of the episode was accepted")
        except (RuntimeError, gym.error.Error):
            pass
    finally:
        env.close()
    try:
        gym.make(eval_env.REFSPEED_ENV_ID, level="hard")
        problems.append("an unknown level name was accepted")
    except ValueError:
        pass
    report("guards", "FAIL" if problems else "PASS",
           "; ".join(problems) if problems else
           "refused: reset without seed, reset with options, step after the end, unknown level name")


def check_policy_file(directory: Path) -> None:
    """Policy files load without pickle and reject bad input."""
    problems = []
    rng = np.random.default_rng(0)
    sizes = [policies.OBSERVATION_SIZE, 32, 16, 2]
    weights = [rng.normal(size=(sizes[i + 1], sizes[i])).astype(np.float32) for i in range(3)]
    biases = [rng.normal(size=(sizes[i + 1],)).astype(np.float32) for i in range(3)]
    path = policies.save_mlp(directory / "random_mlp.npz", weights, biases, "tanh", "random test network")
    loaded = policies.load(path)
    observation = rng.normal(size=policies.OBSERVATION_SIZE).astype(np.float32)
    hidden = np.tanh(weights[1] @ np.tanh(weights[0] @ observation + biases[0]) + biases[1])
    expected = np.clip((weights[2] @ hidden + biases[2])[:1], -1, 1)
    action = loaded.act(observation)
    if action.shape != (1,) or action.dtype != np.float32 or not np.allclose(action, expected, atol=1e-6):
        problems.append(f"network output {action} differs from {expected}")
    ten = policies.load(pure_mpc_file(directory, 10.0))
    if abs(policies.action_to_speed(ten.act(observation)[0]) - 10.0) > 1e-5:
        problems.append("the fixed-speed policy does not set 10 m/s")
    for label, call in (("wrong observation size", lambda: loaded.act(np.zeros(80, dtype=np.float32))),
                        ("observation with NaN", lambda: loaded.act(np.full(policies.OBSERVATION_SIZE, np.nan))),
                        ("fixed-speed action above 1", lambda: policies.save_fixed_speed(directory / "bad.npz", 1.5))):
        try:
            call()
            problems.append(f"{label} was accepted")
        except ValueError:
            pass
    garbage = directory / "garbage.npz"
    garbage.write_bytes(b"this is not a policy file")
    other = directory / "other_format.npz"
    np.savez(other, format=np.array("something-else"), kind=np.array("fixed_speed"), action=np.zeros(1))
    for path in (garbage, other):
        try:
            policies.load(path)
            problems.append(f"{path.name} was accepted")
        except ValueError:
            pass
    report("policy_file", "FAIL" if problems else "PASS",
           "; ".join(problems) if problems else
           "network and fixed-speed files load and act as expected; wrong sizes, NaN, bad actions and bad files are refused")


def check_carry_over(directory: Path) -> None:
    """Measure: does a reused training environment change the episode of a seed?

    The evaluation scripts of the paper run all episodes in one environment
    object. This shows what that does. It is not a test of the harness.
    """
    seeds = list(range(6))
    for label, base_id, policy in (("pure MPC training environment", eval_env.BASE_ENV_IDS[eval_env.PURE_MPC_ENV_ID], None),
                                   ("desired-speed training environment, pure MPC at 10 m/s",
                                    eval_env.BASE_ENV_IDS[eval_env.REFSPEED_ENV_ID], pure_mpc(10.0))):
        reused = raw_env(base_id, "L3")
        sequential = {}
        try:
            for seed in seeds:
                result = rollout(reused, policy, seed, max_steps=200)
                sequential[seed] = (result["trace_sha256"], raw_outcome(reused), result["steps"])
        finally:
            reused.close()
        fresh = {}
        for seed in seeds:
            env = raw_env(base_id, "L3")
            try:
                result = rollout(env, policy, seed, max_steps=200)
                fresh[seed] = (result["trace_sha256"], raw_outcome(env), result["steps"])
            finally:
                env.close()
        trajectories = [seed for seed in seeds if sequential[seed][0] != fresh[seed][0]]
        outcomes = [seed for seed in seeds if sequential[seed][1] != fresh[seed][1]]
        report("carry_over", "INFO",
               f"{label}, L3, seeds {seeds[0]}-{seeds[-1]}: {len(trajectories)} of {len(seeds)} episodes differ from a "
               f"new-instance run when the environment object is reused (first episode excluded by construction: "
               f"{'same' if 0 not in trajectories else 'different'}); outcome changes: {len(outcomes)} "
               f"{[(seed, fresh[seed][1], sequential[seed][1]) for seed in outcomes]}",
               environment=base_id, different_trajectories=trajectories, different_outcomes=outcomes,
               fresh={str(s): fresh[s][1:] for s in seeds}, reused={str(s): sequential[s][1:] for s in seeds})


FINGERPRINT_CASES = [("mpc", "L3", 0), ("mpc", "L3", 2), ("policy", "L3", 0), ("policy", "L3", 2)]


def fingerprints(directory: Path) -> dict:
    artifact = pure_mpc_file(directory, 10.0)
    return {f"{method}/{level}/{seed}": run_episode(method, level, seed, "benchmark.policies:load", artifact)["trace_sha256"]
            for method, level, seed in FINGERPRINT_CASES}


def check_threads(directory: Path) -> None:
    """The episode does not depend on the number of numeric library threads."""
    outputs = {}
    for threads in ("1", "4"):
        env = {**os.environ, "OMP_NUM_THREADS": threads, "OPENBLAS_NUM_THREADS": threads, "MKL_NUM_THREADS": threads}
        done = subprocess.run([sys.executable, "-m", "benchmark.selfcheck", "--fingerprints"], cwd=benchmark.SRC_ROOT,
                              env=env, capture_output=True, text=True, timeout=1800)
        # The solver library also writes to stdout, and not always before the result line.
        lines = [line for line in done.stdout.splitlines() if line.startswith('{"')]
        if done.returncode or not lines:
            report("threads", "FAIL", f"the run with {threads} thread(s) failed: {done.stderr[-400:]}")
            return
        outputs[threads] = json.loads(lines[-1])
    different = [key for key in outputs["1"] if outputs["1"][key] != outputs["4"][key]]
    report("threads", "FAIL" if different else "PASS",
           f"{len(outputs['1']) - len(different)} of {len(outputs['1'])} episodes are identical with 1 and 4 threads"
           + (f"; different: {different}" if different else ""), fingerprints=outputs["1"], different=different)


CHECKS = {
    "policy_file": check_policy_file,
    "guards": check_guards,
    "determinism": check_determinism,
    "order_independence": check_order_independence,
    "horizon": check_horizon,
    "success_flag": check_success_flag,
    "threads": check_threads,
    "carry_over": check_carry_over,
}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Check the evaluation harness.")
    parser.add_argument("--only", nargs="+", choices=list(CHECKS), help="run only these checks")
    parser.add_argument("--output", help="write the results as JSON")
    parser.add_argument("--fingerprints", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    with tempfile.TemporaryDirectory(prefix="mpcrl-selfcheck-") as temporary:
        directory = Path(temporary)
        if args.fingerprints:
            # The environment and the solver library also print to stdout.
            # A caller must take the line that starts with {" .
            print(json.dumps(fingerprints(directory)), flush=True)
            return 0
        for name in args.only or CHECKS:
            CHECKS[name](directory)
    failed = [result["check"] for result in RESULTS if result["status"] == "FAIL"]
    print(f"\n{sum(r['status'] == 'PASS' for r in RESULTS)} passed, {len(failed)} failed"
          + (f": {', '.join(failed)}" if failed else ""))
    if args.output:
        from benchmark.evaluate import provenance
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps({"provenance": provenance(), "results": RESULTS}, indent=1) + "\n")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
