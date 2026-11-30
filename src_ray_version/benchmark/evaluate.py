"""Seeded reference evaluator for the intersection benchmark.

Examples, run from ``src_ray_version``::

    # A policy file in the benchmark interface (the file sets the desired speed of the MPC):
    # pure MPC with a fixed desired speed, or MPC-RL
    python -m benchmark.evaluate --method policy --artifact benchmark/artifacts/pure_mpc_15mps.npz \
        --level L3 --seeds 0-99 --workers 8 --output outputs/pure_mpc_15mps_L3.json

    # The pure MPC environment of the paper (desired speed 10 m/s, the action is ignored)
    python -m benchmark.evaluate --method mpc --level L3 --seeds 0-99 --output outputs/mpc_L3.json

    # The seeds of an AutoKaggle Lite package
    python -m benchmark.evaluate --method policy --artifact POLICY.npz --level L3 \
        --seed-file /path/to/contract.json --output outputs/lite_seeds.json

Each episode uses ``reset(seed=<seed>)`` on a new simulator instance. The
result of a seed does not depend on the other seeds or on their order.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import os
import platform
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import benchmark
from benchmark import eval_env

_POLICY_CACHE: dict = {}


def load_policy(loader: str, artifact: str):
    """Load ``module:function(artifact)`` once per process."""
    key = (loader, artifact)
    if key not in _POLICY_CACHE:
        module, name = loader.split(":", 1)
        _POLICY_CACHE[key] = getattr(importlib.import_module(module), name)(artifact)
    return _POLICY_CACHE[key]


def rollout(env, policy, seed: int, max_steps: int | None = None) -> dict:
    """Run one episode on ``env`` after ``reset(seed=seed)``. Does not close ``env``.

    ``policy`` is an object with ``act(observation)``, or ``None`` for a zero action.
    The trace holds the exact ego state per step. Two runs are identical bit for
    bit only if their ``trace_sha256`` values are equal.
    """
    idle = np.zeros(env.action_space.shape, dtype=np.float32)
    trace, step_seconds, infos = [], [], []
    total_reward, terminated, truncated = 0.0, False, False
    observation, info = env.reset(seed=int(seed))
    if policy is not None and hasattr(policy, "reset"):
        policy.reset()
    while not (terminated or truncated) and (max_steps is None or len(trace) < max_steps):
        action = policy.act(observation) if policy is not None else idle
        started = time.perf_counter()
        observation, reward, terminated, truncated, info = env.step(action)
        step_seconds.append(time.perf_counter() - started)
        total_reward += float(reward)
        ego = env.unwrapped.controlled_vehicles[0]
        trace.append((float(ego.position[0]), float(ego.position[1]), float(ego.speed), float(ego.heading),
                      float(np.asarray(action, dtype=np.float64).reshape(-1)[0]), float(reward)))
        infos.append(info)
    array = np.asarray(trace, dtype=np.float64)
    return {
        "seed": int(seed),
        "steps": len(trace),
        "terminated": bool(terminated),
        "truncated": bool(truncated),
        "episode_return": total_reward,
        "mean_speed": float(array[:, 2].mean()),
        "mean_step_seconds": float(np.mean(step_seconds)),
        "max_step_seconds": float(np.max(step_seconds)),
        "trace_sha256": hashlib.sha256(array.tobytes()).hexdigest(),
        "trace": trace,
        "infos": infos,
    }


def run_episode(method: str, level: str, seed: int, loader: str | None = None, artifact: str | None = None,
                keep_trace: bool = False) -> dict:
    """Run one seeded episode in an evaluation environment and return its record."""
    import gymnasium as gym

    if method == "policy":
        env = gym.make(eval_env.REFSPEED_ENV_ID, level=level)
        policy = load_policy(loader, artifact)
    elif method == "mpc":
        env = gym.make(eval_env.PURE_MPC_ENV_ID, level=level)
        policy = None  # the pure MPC environment ignores the action
    else:
        raise ValueError(f"Unknown method {method!r}.")
    try:
        result = rollout(env, policy, seed)
    finally:
        env.close()
    last = result["infos"][-1]
    record = {
        "seed": int(seed),
        "outcome": last["outcome"],
        "success": bool(last["success"]),
        "steps": int(last["episode_steps"]),
        **{key: result[key] for key in ("episode_return", "mean_speed", "mean_step_seconds",
                                        "max_step_seconds", "trace_sha256")},
    }
    if keep_trace:
        record["trace"] = result["trace"]
    return record


def _episode_job(job):
    return run_episode(*job)


def parse_seeds(text: str) -> list[int]:
    """``"0-99"``, ``"3,7,10-12"``. Seeds are nonnegative integers."""
    seeds: list[int] = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            first, last = part.split("-", 1)
            seeds.extend(range(int(first), int(last) + 1))
        else:
            seeds.append(int(part))
    return seeds


def read_seed_file(path: str) -> list[int]:
    """A JSON list, a JSON object with ``seeds`` (a Lite ``contract.json``), or one integer per line."""
    text = Path(path).read_text()
    try:
        data = json.loads(text)
    except ValueError:
        return [int(line) for line in text.split() if line.strip()]
    if isinstance(data, dict):
        data = data.get("seeds")
    if not isinstance(data, list) or any(type(seed) is not int for seed in data):
        raise ValueError(f"{path} does not contain a list of integer seeds.")
    return data


def wilson_interval(successes: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """95% Wilson score interval for a proportion."""
    if n == 0:
        return (0.0, 1.0)
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


def summarize(records: list[dict]) -> dict:
    n = len(records)
    counts = {name: sum(r["outcome"] == name for r in records) for name in eval_env.OUTCOMES}
    low, high = wilson_interval(counts["success"], n)
    return {
        "episodes": n,
        "counts": counts,
        "success_rate": counts["success"] / n,
        "success_rate_ci95": [low, high],
        "collision_rate": counts["collision"] / n,
        "off_road_rate": counts["off_road"] / n,
        "timeout_rate": counts["timeout"] / n,
        "mean_steps": float(np.mean([r["steps"] for r in records])),
        "mean_step_seconds": float(np.mean([r["mean_step_seconds"] for r in records])),
        "max_step_seconds": float(np.max([r["max_step_seconds"] for r in records])),
        "mean_episode_return": float(np.mean([r["episode_return"] for r in records])),
    }


def sha256_file(path) -> str:
    value = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def portable_path(path) -> str:
    """The path inside ``src_ray_version``, or only the file name for a file outside it.

    Result files are shared. They must not carry the directory names of one machine.
    """
    path = Path(path).resolve()
    try:
        return path.relative_to(benchmark.SRC_ROOT.resolve()).as_posix()
    except ValueError:
        return path.name


def provenance() -> dict:
    def git(*args):
        try:
            return subprocess.run(["git", *args], cwd=benchmark.SRC_ROOT, check=True, capture_output=True,
                                  text=True, timeout=30).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None

    from importlib import metadata
    versions = {}
    for package in ("numpy", "gymnasium", "casadi", "shapely", "scipy", "pandas", "pygame"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    # Changed and untracked code. A result is tied to the commit only if this list is empty.
    status = git("status", "--porcelain", "--untracked-files=all", "--", "benchmark", "highway-env", "utils")
    return {
        "git_commit": git("rev-parse", "HEAD"),
        "git_uncommitted_code": None if status is None else [line[3:] for line in status.splitlines()],
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": versions,
        "threads": {name: os.environ.get(name) for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
    }


def evaluate(method: str, level: str, seeds: list[int], loader: str | None = None, artifact: str | None = None,
             workers: int = 1, progress: bool = True) -> dict:
    if len(set(seeds)) != len(seeds):
        raise ValueError("The seed list contains a seed more than once.")
    if method == "policy":
        if not artifact:
            raise ValueError("--method policy needs --artifact.")
        artifact = str(Path(artifact).resolve())
        load_policy(loader, artifact)  # fail before the run if the file is not valid
    jobs = [(method, level, seed, loader, artifact) for seed in seeds]
    started = time.perf_counter()
    records = []
    if workers <= 1:
        iterator = map(_episode_job, jobs)
        pool = None
    else:
        pool = ProcessPoolExecutor(max_workers=workers)
        iterator = pool.map(_episode_job, jobs, chunksize=1)
    try:
        for index, record in enumerate(iterator, start=1):
            records.append(record)
            if progress:
                print(f"[{index:>5}/{len(jobs)}] seed {record['seed']:>10}  {record['outcome']:<9} "
                      f"{record['steps']:>3} steps  {record['mean_step_seconds'] * 1000:6.1f} ms/step", flush=True)
    finally:
        if pool is not None:
            pool.shutdown()
    return {
        "format": "mpcrl-intersection-eval-v1",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "protocol": {
            "method": method,
            "env_id": eval_env.REFSPEED_ENV_ID if method == "policy" else eval_env.PURE_MPC_ENV_ID,
            "base_env_id": eval_env.BASE_ENV_IDS[eval_env.REFSPEED_ENV_ID if method == "policy" else eval_env.PURE_MPC_ENV_ID],
            "level": level,
            "traffic": eval_env.LEVELS[level],
            "level_aliases": eval_env.LEVEL_ALIASES[level],
            "max_episode_steps": eval_env.MAX_EPISODE_STEPS,
            "control_hz": eval_env.CONTROL_HZ,
            "seeding": "env.reset(seed=seed) on a new simulator instance per episode",
            "success": "ego on an exit lane, at least 25 m along it, no collision, within the step limit",
        },
        "artifact": None if method != "policy" else {"path": portable_path(artifact), "sha256": sha256_file(artifact),
                                                     "loader": loader},
        "provenance": provenance(),
        "wall_seconds": time.perf_counter() - started,
        "workers": workers,
        "summary": summarize(records),
        "episodes": records,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Seeded reference evaluation of the intersection benchmark.")
    parser.add_argument("--method", choices=["policy", "mpc"], required=True,
                        help="policy: a policy file sets the desired speed of the MPC (pure MPC with a fixed desired speed, "
                             "or MPC-RL). mpc: the pure MPC environment of the paper, desired speed 10 m/s.")
    parser.add_argument("--artifact", help="policy file (.npz), for --method policy")
    parser.add_argument("--loader", default="benchmark.policies:load", help="module:function that loads the artifact")
    parser.add_argument("--level", choices=list(eval_env.LEVELS), default="L3",
                        help="traffic level; L1=2 vehicles/0.1, L2=5/0.3, L3=10/0.6, L4=15/0.9")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--seeds", help='for example "0-99" or "3,7,10-12"')
    group.add_argument("--seed-file", help="JSON list, a Lite contract.json, or one integer per line")
    parser.add_argument("--workers", type=int, default=1, help="parallel processes")
    parser.add_argument("--output", required=True, help="path of the JSON result")
    parser.add_argument("--quiet", action="store_true", help="do not print one line per episode")
    args = parser.parse_args(argv)

    seeds = parse_seeds(args.seeds) if args.seeds else read_seed_file(args.seed_file)
    if not seeds:
        parser.error("No seeds given.")
    result = evaluate(args.method, args.level, seeds, args.loader, args.artifact, args.workers, not args.quiet)
    result["seed_source"] = args.seeds if args.seeds else f"file {Path(args.seed_file).name}"
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")
    summary = result["summary"]
    print(f"{args.method} {args.level}: success {summary['success_rate'] * 100:.1f}% "
          f"(95% CI {summary['success_rate_ci95'][0] * 100:.1f}-{summary['success_rate_ci95'][1] * 100:.1f}), "
          f"collision {summary['collision_rate'] * 100:.1f}%, off-road {summary['off_road_rate'] * 100:.1f}%, "
          f"timeout {summary['timeout_rate'] * 100:.1f}%, n={summary['episodes']}, "
          f"{summary['mean_step_seconds'] * 1000:.1f} ms/step -> {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
