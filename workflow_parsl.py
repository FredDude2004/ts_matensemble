"""Adaptive Thompson Sampling workflow using Parsl with Flux execution.

The experiment uses the same basic problem as workflow_matensemble.py:

1. Each arm has an unknown Bernoulli reward probability.
2. The workflow evaluates each arm once to initialize the Beta posteriors.
3. It then uses Thompson Sampling to choose additional arms.
4. Each task receives a simulated runtime sampled from a Gamma distribution.
5. Parsl AppFutures notify the driver when tasks finish; the driver updates the
   posterior and dynamically submits replacement tasks.

The Parsl FluxExecutor starts its own local Flux instance by default. The
--flux-test-size option adds Flux's --test-size setting to that startup command.
"""

from __future__ import annotations

import argparse
import json
import queue
import time
from pathlib import Path
from typing import Any

import numpy as np
import parsl
from parsl import python_app
from parsl.config import Config
from parsl.executors import FluxExecutor


# Every invocation becomes a Parsl task and is submitted to the Flux executor.
# Import modules inside the app because Parsl workers do not rely on this
# script's module-level imports being present in their process.
@python_app(executors=["flux"], cache=False)
def evaluate_arm(
    arm: int,
    requested_delay: float,
    probabilities_file: str,
    task_id: int,
    parsl_resource_specification: dict | None = None,
) -> dict[str, Any]:
    import time
    from pathlib import Path

    import numpy as np

    task_started = time.perf_counter()
    probabilities = np.load(Path(probabilities_file))
    arm_probability = float(probabilities[int(arm)])

    rng = np.random.default_rng()
    reward = int(rng.binomial(n=1, p=arm_probability))

    sleep_started = time.perf_counter()
    time.sleep(max(0.0, float(requested_delay)))
    measured_sleep = time.perf_counter() - sleep_started
    measured_task_time = time.perf_counter() - task_started

    return {
        "task_id": int(task_id),
        "arm": int(arm),
        "arm_probability": arm_probability,
        "reward": reward,
        "requested_delay": float(requested_delay),
        "measured_sleep": float(measured_sleep),
        "measured_task_time": float(measured_task_time),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run adaptive Thompson Sampling with Parsl + FluxExecutor."
    )
    parser.add_argument(
        "--size",
        choices=("small", "med", "large", "xlarge"),
        default="med",
        help="Experiment JSON name under ./experiements/ (default: med).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional path to an experiment JSON file; overrides --size.",
    )
    parser.add_argument(
        "--shape", type=float, default=2.0, help="Gamma shape parameter."
    )
    parser.add_argument(
        "--scale", type=float, default=1.0, help="Gamma scale parameter in seconds."
    )
    parser.add_argument(
        "--max-in-flight",
        type=int,
        default=4,
        help="Maximum number of submitted-but-not-yet-processed tasks.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional controller RNG seed. Omit it for a fresh random run.",
    )
    parser.add_argument(
        "--flux-test-size",
        type=int,
        default=4,
        help="Pass --test-size=N to the Flux instance started by Parsl; use 0 for Flux's default.",
    )
    parser.add_argument(
        "--flux-path",
        type=str,
        default=None,
        help="Optional path to the flux executable. By default Parsl searches PATH.",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=Path("runinfo_parsl"),
        help="Directory for Parsl run metadata.",
    )
    parser.add_argument(
        "--state-out",
        type=Path,
        default=Path("shared/parsl_thompson_state.json"),
        help="Where to write the final experiment state as JSON.",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("reports/parsl_thompson_report.txt"),
        help="Where to write the human-readable report.",
    )
    return parser.parse_args()


def load_experiment(config_path: Path) -> tuple[dict[str, Any], Path, np.ndarray]:
    if not config_path.exists():
        raise FileNotFoundError(
            f"Experiment config not found: {config_path}\n"
            "Pass --config PATH or place the JSON under ./experiements/."
        )

    config = json.loads(config_path.read_text(encoding="utf-8"))
    num_arms = int(config["num_arms"])
    time_steps = int(config.get("time-steps", config.get("time_steps")))
    probability_value = Path(config["probabilities"])

    if probability_value.is_absolute():
        probabilities_file = probability_value
    else:
        # Match the original workflow's current-working-directory behavior,
        # while also supporting paths relative to the JSON file.
        cwd_candidate = Path.cwd() / probability_value
        config_parent = config_path.resolve().parent
        config_candidate = config_parent / probability_value
        project_root_candidate = config_parent.parent / probability_value
        candidates = (cwd_candidate, config_candidate, project_root_candidate)
        probabilities_file = next(
            (candidate for candidate in candidates if candidate.exists()),
            cwd_candidate,
        )

    probabilities_file = probabilities_file.resolve()
    if not probabilities_file.exists():
        raise FileNotFoundError(
            f"True-probability array not found: {probabilities_file}"
        )

    probabilities = np.asarray(np.load(probabilities_file), dtype=float).reshape(-1)
    if len(probabilities) != num_arms:
        raise ValueError(
            f"Config declares {num_arms} arms, but {probabilities_file} contains "
            f"{len(probabilities)} probabilities."
        )
    if not np.all((probabilities >= 0.0) & (probabilities <= 1.0)):
        raise ValueError("Every arm probability must be between 0 and 1.")
    if time_steps < num_arms:
        raise ValueError(
            f"time-steps ({time_steps}) must be at least num_arms ({num_arms}) "
            "so every arm can be evaluated during initial exploration."
        )

    return config, probabilities_file, probabilities


def make_flux_config(args: argparse.Namespace) -> Config:
    executor_options: dict[str, Any] = {"label": "flux"}

    if args.flux_path:
        executor_options["flux_path"] = args.flux_path

    if args.flux_test_size > 0:
        # FluxExecutor formats these placeholders when launching its managed
        # Flux instance. Keep cert_dir because current Parsl versions enable
        # authenticated manager communication by default.
        executor_options["launch_cmd"] = (
            "{flux} start --test-size="
            f"{args.flux_test_size} "
            "{python} {manager} {protocol} {hostname} {port} --cert-dir {cert_dir}"
        )

    args.run_dir.mkdir(parents=True, exist_ok=True)
    flux_executor = FluxExecutor(**executor_options)
    return Config(
        executors=[flux_executor],
        run_dir=str(args.run_dir.resolve()),
        retries=0,
    )


def write_outputs(
    *,
    args: argparse.Namespace,
    experiment_config: dict[str, Any],
    probabilities_file: Path,
    probabilities: np.ndarray,
    alpha: list[float],
    beta: list[float],
    pulls: list[int],
    task_records: list[dict[str, Any]],
    generated: int,
    completed: int,
    total_rewards: int,
    cumulative_regret: float,
    max_in_flight_seen: int,
    workflow_seconds: float,
    parsl_setup_seconds: float,
    cleanup_seconds: float,
    shape: float,
    scale: float,
) -> None:
    best_arm = int(np.argmax(probabilities))
    most_pulled_arm = int(np.argmax(pulls))
    avg_regret = cumulative_regret / completed if completed else 0.0
    reward_rate = total_rewards / completed if completed else 0.0

    requested_durations = [r["requested_delay"] for r in task_records]
    measured_task_times = [r["measured_task_time"] for r in task_records]
    measured_sleeps = [r["measured_sleep"] for r in task_records]

    def duration_stats(values: list[float]) -> tuple[float, float, float]:
        if not values:
            return 0.0, 0.0, 0.0
        arr = np.asarray(values, dtype=float)
        return float(np.mean(arr)), float(np.median(arr)), float(np.percentile(arr, 95))

    requested_mean, requested_median, requested_p95 = duration_stats(
        requested_durations
    )
    sleep_mean, sleep_median, sleep_p95 = duration_stats(measured_sleeps)
    task_mean, task_median, task_p95 = duration_stats(measured_task_times)

    final_state = {
        "workflow_manager": "Parsl",
        "executor": "FluxExecutor",
        "num_arms": int(experiment_config["num_arms"]),
        "time-steps": int(
            experiment_config.get("time-steps", experiment_config.get("time_steps"))
        ),
        "probabilities": str(probabilities_file),
        "gamma": {"shape": shape, "scale": scale},
        "max_in_flight": args.max_in_flight,
        "max_in_flight_seen": max_in_flight_seen,
        "generated": generated,
        "completed": completed,
        "total_rewards": total_rewards,
        "cumulative_regret": cumulative_regret,
        "average_regret": avg_regret,
        "alpha": alpha,
        "beta": beta,
        "pulls": pulls,
        "task_records": task_records,
        "timing": {
            "parsl_setup_seconds": parsl_setup_seconds,
            "workflow_wall_seconds": workflow_seconds,
            "cleanup_seconds": cleanup_seconds,
            "requested_gamma_mean_seconds": requested_mean,
            "requested_gamma_median_seconds": requested_median,
            "requested_gamma_p95_seconds": requested_p95,
            "measured_sleep_mean_seconds": sleep_mean,
            "measured_sleep_median_seconds": sleep_median,
            "measured_sleep_p95_seconds": sleep_p95,
            "measured_task_mean_seconds": task_mean,
            "measured_task_median_seconds": task_median,
            "measured_task_p95_seconds": task_p95,
            "tasks_per_workflow_second": (
                completed / workflow_seconds if workflow_seconds else 0.0
            ),
        },
    }

    args.state_out.parent.mkdir(parents=True, exist_ok=True)
    args.state_out.write_text(json.dumps(final_state, indent=4), encoding="utf-8")

    report = f"""PARSL THOMPSON SAMPLING REPORT
==============================

Workflow manager: Parsl
Execution system: FluxExecutor

EXPERIMENT
----------
Arms: {len(probabilities)}
Requested pulls: {final_state['time-steps']}
Generated pulls: {generated}
Completed pulls: {completed}
Gamma shape: {shape}
Gamma scale: {scale} seconds
Maximum in-flight tasks: {args.max_in_flight}
Observed maximum in-flight tasks: {max_in_flight_seen}

THOMPSON SAMPLING RESULTS
------------------------
Best arm: Arm {best_arm + 1} (true probability: {probabilities[best_arm]:.4f})
Most selected arm: Arm {most_pulled_arm + 1} ({pulls[most_pulled_arm]} pulls)
Total rewards: {total_rewards}/{completed} ({reward_rate:.2%})
Cumulative regret: {cumulative_regret:.4f}
Average regret: {avg_regret:.4f}

TIMING
------
Parsl/Flux setup: {parsl_setup_seconds:.3f} seconds
Workflow wall clock: {workflow_seconds:.3f} seconds
Parsl cleanup: {cleanup_seconds:.3f} seconds
Tasks per workflow second: {final_state['timing']['tasks_per_workflow_second']:.3f}

Requested Gamma delay: mean={requested_mean:.3f}s, median={requested_median:.3f}s, p95={requested_p95:.3f}s
Measured sleep:         mean={sleep_mean:.3f}s, median={sleep_median:.3f}s, p95={sleep_p95:.3f}s
Measured task time:     mean={task_mean:.3f}s, median={task_median:.3f}s, p95={task_p95:.3f}s

PULLS PER ARM
-------------
"""
    report += "\n".join(
        f"Arm {i + 1:>3}: {pull_count:>7} pulls | true probability={probabilities[i]:.4f}"
        for i, pull_count in enumerate(pulls)
    )
    report += f"\n\nFull state: {args.state_out}\n"

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(report, encoding="utf-8")
    print(report)
    print(f"State written to: {args.state_out}")
    print(f"Report written to: {args.report}")


def run_workflow(
    *,
    args: argparse.Namespace,
    experiment_config: dict[str, Any],
    probabilities_file: Path,
    probabilities: np.ndarray,
) -> tuple[
    list[float],
    list[float],
    list[int],
    list[dict[str, Any]],
    int,
    int,
    int,
    float,
    int,
    float,
]:
    num_arms = int(experiment_config["num_arms"])
    total_steps = int(
        experiment_config.get("time-steps", experiment_config.get("time_steps"))
    )
    shape = float(args.shape)
    scale = float(args.scale)

    if shape <= 0.0 or scale <= 0.0:
        raise ValueError("Gamma shape and scale must both be greater than zero.")
    if args.max_in_flight < 1:
        raise ValueError("--max-in-flight must be at least 1.")

    rng = np.random.default_rng(args.seed)
    alpha = [1.0] * num_arms
    beta = [1.0] * num_arms
    pulls = [0] * num_arms
    task_records: list[dict[str, Any]] = []
    total_rewards = 0
    cumulative_regret = 0.0
    generated = 0
    completed = 0
    max_in_flight_seen = 0
    pending: dict[Any, dict[str, Any]] = {}
    completed_queue: queue.Queue[Any] = queue.Queue()
    best_probability = float(np.max(probabilities))
    progress_interval = max(1, total_steps // 10)

    def submit_pull(arm: int, phase: str) -> None:
        nonlocal generated, max_in_flight_seen
        task_id = generated + 1
        requested_delay = float(rng.gamma(shape=shape, scale=scale))
        future = evaluate_arm(
            int(arm),
            requested_delay,
            str(probabilities_file),
            task_id,
            parsl_resource_specification={"num_tasks": 1, "cores_per_task": 1},
        )
        pending[future] = {
            "task_id": task_id,
            "arm": int(arm),
            "phase": phase,
            "requested_delay": requested_delay,
        }
        future.add_done_callback(completed_queue.put)
        generated += 1
        max_in_flight_seen = max(max_in_flight_seen, len(pending))

    def process_one_completion_batch() -> int:
        nonlocal completed, total_rewards, cumulative_regret
        finished = [completed_queue.get()]
        while True:
            try:
                finished.append(completed_queue.get_nowait())
            except queue.Empty:
                break

        for future in finished:
            metadata = pending.pop(future)
            result = future.result()  # Re-raises task errors in the driver.
            arm = int(result["arm"])
            reward = int(result["reward"])
            arm_probability = float(result["arm_probability"])

            alpha[arm] += reward
            beta[arm] += 1 - reward
            pulls[arm] += 1
            total_rewards += reward
            cumulative_regret += best_probability - arm_probability
            completed += 1

            task_records.append(
                {
                    "task_id": int(result["task_id"]),
                    "arm": arm + 1,
                    "phase": metadata["phase"],
                    "arm_probability": arm_probability,
                    "reward": reward,
                    "requested_delay": float(result["requested_delay"]),
                    "measured_sleep": float(result["measured_sleep"]),
                    "measured_task_time": float(result["measured_task_time"]),
                }
            )

        if completed % progress_interval == 0 or completed == total_steps:
            print(
                f"[progress] {completed}/{total_steps} completed | "
                f"generated={generated} | in_flight={len(pending)} | "
                f"rewards={total_rewards} | regret={cumulative_regret:.3f}",
                flush=True,
            )
        return len(finished)

    workflow_started = time.perf_counter()

    # Phase 1: explore each arm once. This phase is parallel, but it finishes
    # before the first adaptive Thompson-sampling decisions are made.
    next_initial_arm = 0
    while next_initial_arm < num_arms or pending:
        while next_initial_arm < num_arms and len(pending) < args.max_in_flight:
            submit_pull(next_initial_arm, phase="initial_exploration")
            next_initial_arm += 1
        if pending:
            process_one_completion_batch()

    # Phase 2: asynchronously adapt. Every completion updates the posterior;
    # newly available slots are filled using the current Beta distributions.
    while generated < total_steps or pending:
        while generated < total_steps and len(pending) < args.max_in_flight:
            samples = rng.beta(np.asarray(alpha), np.asarray(beta))
            selected_arm = int(np.argmax(samples))
            submit_pull(selected_arm, phase="adaptive_thompson_sampling")
        if pending:
            process_one_completion_batch()

    workflow_seconds = time.perf_counter() - workflow_started
    return (
        alpha,
        beta,
        pulls,
        task_records,
        generated,
        completed,
        total_rewards,
        cumulative_regret,
        max_in_flight_seen,
        workflow_seconds,
    )


def main() -> None:
    args = parse_args()
    config_path = args.config or Path("experiements") / f"{args.size}.json"
    experiment_config, probabilities_file, probabilities = load_experiment(config_path)

    flux_config = make_flux_config(args)
    setup_started = time.perf_counter()
    with parsl.load(flux_config):
        parsl_ready = time.perf_counter()
        (
            alpha,
            beta,
            pulls,
            task_records,
            generated,
            completed,
            total_rewards,
            cumulative_regret,
            max_in_flight_seen,
            workflow_seconds,
        ) = run_workflow(
            args=args,
            experiment_config=experiment_config,
            probabilities_file=probabilities_file,
            probabilities=probabilities,
        )
    finished = time.perf_counter()

    parsl_setup_seconds = parsl_ready - setup_started
    cleanup_seconds = max(0.0, finished - parsl_ready - workflow_seconds)

    write_outputs(
        args=args,
        experiment_config=experiment_config,
        probabilities_file=probabilities_file,
        probabilities=probabilities,
        alpha=alpha,
        beta=beta,
        pulls=pulls,
        task_records=task_records,
        generated=generated,
        completed=completed,
        total_rewards=total_rewards,
        cumulative_regret=cumulative_regret,
        max_in_flight_seen=max_in_flight_seen,
        workflow_seconds=workflow_seconds,
        parsl_setup_seconds=parsl_setup_seconds,
        cleanup_seconds=cleanup_seconds,
        shape=float(args.shape),
        scale=float(args.scale),
    )


if __name__ == "__main__":
    main()
