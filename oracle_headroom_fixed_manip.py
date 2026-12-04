"""Independent-probe oracle headroom for fixed-goal manipulation tasks.

The first B trials rank A candidates. Later trials alone score each selection.
All geometric baselines use the A terminal state and fixed task geometry only.
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from environment import Environment
from retrieval_skill import _box_route_clearance, retrieval_waypoints


METHODS = ("first_a_success", "leftmost_box", "rightmost_box",
           "upper_box", "lower_box", "farthest_from_lane",
           "same_first_dock_side", "opposite_first_dock_side",
           "same_first_target_side", "opposite_first_target_side",
           "closest_robot_to_target", "robot_facing_target",
           "dock_pose_clearance",
           "projected_conveyor_clearance",
           "nominal_route_clearance", "best_route_clearance", "mean_route_clearance",
           "scripted_teacher_fastest",
           "b_probe_oracle", "hindsight_max")
BASELINES = METHODS[:-2]
STATE_ONLY_BASELINES = tuple(method for method in BASELINES
                             if method != "scripted_teacher_fastest")


def route_score(layout_seed: int, box: list[float],
                task_variant: str = "fixed_manipulation",
                box_heading: float = 0.0,
                best_route: bool = True,
                second_target: bool = False,
                retrieval_geometry: str = "far",
                robot_position: list[float] | None = None) -> float:
    """Best nominal box clearance over four fixed upper/lower route choices."""
    env = Environment(layout_seed, retrieval_mode=True, task_variant=task_variant,
                      retrieval_geometry=retrieval_geometry)
    env.box = np.asarray(box, dtype=float)
    env.box_heading = box_heading
    if robot_position is not None and not second_target:
        env.robot = np.asarray(robot_position, dtype=float)
    if second_target:
        if env.secondary_target is None:
            raise ValueError("task has no second target")
        env.target = env.secondary_target.copy()
        env.dropoff = env.secondary_dropoff.copy()
    scores = []
    route_choices = ((-1, 1), (1, 1), (-1, -1), (1, -1)) if best_route else ((1, 1),)
    magnitude = 1.8 if task_variant == "oriented_box" else 1.0
    for outbound_side, inbound_side in route_choices:
        outbound, inbound = retrieval_waypoints(
            env, route_offsets=(outbound_side * magnitude, inbound_side * magnitude))
        scores.append(min(
            _box_route_clearance(env, [env.robot, *outbound], env.robot_radius),
            _box_route_clearance(env, [env.target, *inbound], env.payload_half_length)))
    return float(max(scores))


def dock_pose_score(box: list[float], box_heading: float,
                    dock_positions: tuple[np.ndarray, ...]) -> float:
    """Signed SAT separation of the parked box from both fixed payload poses."""
    center = np.asarray(box, dtype=float)
    along = np.array([np.cos(box_heading), np.sin(box_heading)])
    across = np.array([-along[1], along[0]])
    payload_along = np.array([1.0, 0.0])
    payload_across = np.array([0.0, 1.0])
    axes = (along, across, payload_along, payload_across)
    scores = []
    for dock in dock_positions:
        displacement = np.asarray(dock) - center
        gaps = []
        for axis in axes:
            box_radius = 0.75 * abs(np.dot(along, axis)) + 0.25 * abs(np.dot(across, axis))
            payload_radius = (0.75 * abs(np.dot(payload_along, axis))
                              + 0.25 * abs(np.dot(payload_across, axis)))
            gaps.append(abs(np.dot(displacement, axis)) - box_radius - payload_radius)
        scores.append(max(gaps))
    return float(min(scores))


def projected_box(box: list[float], velocity: list[float], lane_y: float,
                  steps: int) -> list[float]:
    """Forecast the belt alone, without running a B policy."""
    point = np.asarray(box, dtype=float).copy()
    motion = np.asarray(velocity, dtype=float).copy()
    for _ in range(steps):
        proposed = point + motion
        if abs(proposed[1] - lane_y) > 2.4:
            motion[1] *= -1
            proposed = point + motion
        point = proposed
    return point.tolist()


def choose(candidates: list[dict], method: str) -> int:
    eligible = [index for index, item in enumerate(candidates) if item["a_success"]]
    if not eligible:
        return 0
    if method == "first_a_success":
        return eligible[0]
    key = {
        "leftmost_box": lambda item: -item["terminal_box"][0],
        "rightmost_box": lambda item: item["terminal_box"][0],
        "upper_box": lambda item: item["terminal_box"][1],
        "lower_box": lambda item: -item["terminal_box"][1],
        "farthest_from_lane": lambda item: item["lane_distance"],
        "same_first_dock_side": lambda item: item.get("same_first_dock_side", 0.0),
        "opposite_first_dock_side": lambda item: -item.get("same_first_dock_side", 0.0),
        "same_first_target_side": lambda item: item.get("same_first_target_side", 0.0),
        "opposite_first_target_side": lambda item: -item.get("same_first_target_side", 0.0),
        "closest_robot_to_target": lambda item: item.get("closest_robot_to_target", 0.0),
        "robot_facing_target": lambda item: item.get("robot_facing_target", 0.0),
        "dock_pose_clearance": lambda item: item.get("dock_pose_clearance", 0.0),
        "projected_conveyor_clearance": lambda item: item.get("projected_conveyor_clearance", 0.0),
        "nominal_route_clearance": lambda item: item["nominal_route_score"],
        "best_route_clearance": lambda item: item["route_score"],
        "mean_route_clearance": lambda item: item["mean_route_score"],
        "scripted_teacher_fastest": lambda item: item["scripted_route_score"],
        "b_probe_oracle": lambda item: item["probe_rate"],
        "hindsight_max": lambda item: item["evaluation_rate"],
    }.get(method)
    if key is None:
        raise ValueError(f"unknown method: {method}")
    return max(eligible, key=lambda index: key(candidates[index]))


def paired_difference(layouts: list[dict], budget: int, first: str,
                      second: str, rng: np.random.Generator) -> dict:
    differences = np.asarray([
        layout["selected"][str(budget)][first]["evaluation_rate"]
        - layout["selected"][str(budget)][second]["evaluation_rate"]
        for layout in layouts], dtype=float)
    indices = rng.integers(0, len(layouts), size=(10000, len(layouts)))
    return {"mean": float(differences.mean()),
            "layout_bootstrap_95_interval": np.quantile(
                differences[indices].mean(axis=1), [0.025, 0.975]).tolist(),
            "different_selections": sum(
                layout["selected"][str(budget)][first]["a_sample"]
                != layout["selected"][str(budget)][second]["a_sample"]
                for layout in layouts)}


def crossfit_probe_curve(grouped: dict, layouts: list[dict], budget: int,
                         outcome_key: str = "learned_b") -> dict:
    """Rotate the held-out B trial; never use it to rank its own candidate."""
    counts = (1, 2, 4, 7)
    rows = []
    for layout in layouts:
        seed = layout["layout_seed"]
        candidates = layout["candidates"][:budget]
        outcomes = [np.asarray([float(row[outcome_key]["success"])
                                for row in sorted(grouped[seed][item["a_sample"]],
                                                  key=lambda row: row["b_sample"])])
                    if item["a_success"] else np.zeros(
                        len(next(iter(grouped[seed].values()))))
                    for item in candidates]
        trials = len(outcomes[0])
        eligible = [index for index, item in enumerate(candidates) if item["a_success"]]
        if max(counts) >= trials:
            raise ValueError("crossfit needs at least eight B trials per candidate")
        oracle = {}
        for count in counts:
            held_out_results = []
            for held_out in range(trials):
                probes = [(held_out + offset) % trials for offset in range(1, count + 1)]
                selected = (max(eligible, key=lambda index: outcomes[index][probes].mean())
                            if eligible else 0)
                held_out_results.append(outcomes[selected][held_out])
            oracle[str(count)] = float(np.mean(held_out_results))
        baseline = {method: float(outcomes[choose(candidates, method)].mean())
                    for method in BASELINES}
        rows.append({"oracle": oracle, "baseline": baseline})
    rng = np.random.default_rng(2031)
    sampled = rng.integers(0, len(rows), size=(10000, len(rows)))
    gains = {}
    for method in BASELINES:
        differences = np.asarray([row["oracle"]["7"] - row["baseline"][method]
                                  for row in rows])
        gains[method] = {"mean": float(differences.mean()),
                         "layout_bootstrap_95_interval": np.quantile(
                             differences[sampled].mean(axis=1), [0.025, 0.975]).tolist()}
    return {"probe_counts": list(counts), "b_trials_per_candidate": trials,
            "independent_evaluation_rate_by_probe_count": {
                str(count): float(np.mean([row["oracle"][str(count)] for row in rows]))
                for count in counts},
            "baseline_rates_on_same_folds": {method: float(np.mean([
                row["baseline"][method] for row in rows])) for method in BASELINES},
            "seven_probe_oracle_minus_baselines": gains,
            "note": "Held-out folds overlap; uncertainty is resampled by layout"}


def analyze(report: dict, probe_trials: int = 4,
            budgets: tuple[int, ...] = (1, 2, 4, 6)) -> dict:
    if (report.get("task_variant") not in ("fixed_manipulation", "oriented_box")
            or not report.get("common_b_seeds") or not report.get("collision_filter")
            or not isinstance(report.get("b_action_budget"), int)
            or report["b_action_budget"] < 1):
        raise ValueError("requires fixed-goal manipulation evaluation with shared B seeds, collision filter, and a positive B action budget")
    if probe_trials < 1 or min(budgets) < 1:
        raise ValueError("probe and candidate budgets must be positive")
    grouped = defaultdict(lambda: defaultdict(list))
    outcome_key = report.get("outcome_key", "learned_b")
    for row in report["episodes"]:
        grouped[int(row["layout_seed"])][int(row["a_sample"])].append(row)
    if not grouped or max(budgets) > min(len(samples) for samples in grouped.values()):
        raise ValueError("candidate budgets exceed the shared A pool")
    if set(grouped) != set(report["layout_seeds"]):
        raise ValueError("layout seed list does not match episodes")
    layouts = []
    failure_statuses = Counter()
    for layout_seed, samples in sorted(grouped.items()):
        geometry = Environment(layout_seed, retrieval_mode=True,
                               task_variant=report["task_variant"],
                               retrieval_geometry=report.get("retrieval_geometry", "far"))
        candidates = []
        for a_sample, rows in sorted(samples.items()):
            rows.sort(key=lambda row: row["b_sample"])
            if (len(rows) <= probe_trials or [row["b_sample"] for row in rows]
                    != list(range(len(rows))) or len({row["a_success"] for row in rows}) != 1):
                raise ValueError("each A candidate needs complete, consistent B trials")
            first = rows[0]
            candidate = {"a_sample": a_sample, "a_success": bool(first["a_success"]),
                         "terminal_box": first["terminal_box"],
                         "terminal_box_heading": first.get("terminal_box_heading", 0.0),
                         "terminal_robot": first.get("terminal_robot", geometry.start.tolist()),
                         "terminal_robot_heading": first.get("terminal_robot_heading", 0.0),
                         "terminal_box_velocity": first.get("terminal_box_velocity", [0.0, 0.0]),
                         "probe_rate": 0.0,
                         "evaluation_rate": 0.0, "lane_distance": 0.0,
                         "same_first_dock_side": 0.0,
                         "same_first_target_side": 0.0,
                         "closest_robot_to_target": 0.0,
                         "robot_facing_target": 0.0,
                         "dock_pose_clearance": 0.0,
                         "projected_conveyor_clearance": 0.0,
                         "route_score": 0.0, "mean_route_score": 0.0,
                         "nominal_route_score": 0.0,
                         "scripted_route_score": -1e6}
            if candidate["a_success"]:
                box = np.asarray(candidate["terminal_box"])
                candidate["lane_distance"] = float(abs(box[1] - geometry.start[1]))
                candidate["same_first_dock_side"] = float(
                    (box[1] - geometry.start[1])
                    * np.sign(geometry.dropoff[1] - geometry.start[1]))
                candidate["same_first_target_side"] = float(
                    (box[1] - geometry.start[1])
                    * np.sign(geometry.target[1] - geometry.start[1]))
                robot = np.asarray(candidate["terminal_robot"])
                target_vector = geometry.target - robot
                candidate["closest_robot_to_target"] = -float(
                    np.linalg.norm(target_vector))
                candidate["robot_facing_target"] = float(np.dot(
                    np.array([np.cos(candidate["terminal_robot_heading"]),
                              np.sin(candidate["terminal_robot_heading"])]),
                    target_vector / max(np.linalg.norm(target_vector), 1e-8)))
                if report["task_variant"] == "oriented_box":
                    docks = ((geometry.dropoff, geometry.secondary_dropoff)
                             if report.get("dual_retrieval") else (geometry.dropoff,))
                    candidate["dock_pose_clearance"] = dock_pose_score(
                        candidate["terminal_box"], candidate["terminal_box_heading"],
                        docks)
                candidate["route_score"] = route_score(
                    layout_seed, candidate["terminal_box"], report["task_variant"],
                    candidate["terminal_box_heading"],
                    retrieval_geometry=report.get("retrieval_geometry", "far"),
                    robot_position=candidate["terminal_robot"])
                candidate["mean_route_score"] = candidate["route_score"]
                candidate["nominal_route_score"] = route_score(
                    layout_seed, candidate["terminal_box"], report["task_variant"],
                    candidate["terminal_box_heading"], best_route=False,
                    retrieval_geometry=report.get("retrieval_geometry", "far"),
                    robot_position=candidate["terminal_robot"])
                if report.get("dual_retrieval"):
                    second_score = route_score(
                        layout_seed, candidate["terminal_box"], report["task_variant"],
                        candidate["terminal_box_heading"], second_target=True,
                        retrieval_geometry=report.get("retrieval_geometry", "far"))
                    candidate["mean_route_score"] = (
                        candidate["route_score"] + second_score) / 2
                    candidate["route_score"] = min(
                        candidate["route_score"], second_score)
                    candidate["nominal_route_score"] = min(
                        candidate["nominal_route_score"], route_score(
                            layout_seed, candidate["terminal_box"], report["task_variant"],
                            candidate["terminal_box_heading"], best_route=False,
                            second_target=True,
                            retrieval_geometry=report.get("retrieval_geometry", "far")))
                if report.get("retrieval_geometry") == "conveyor":
                    forecast_scores = []
                    times = ((80, False), (180, False), (300, True), (430, True))
                    for time, second in times:
                        forecast = projected_box(
                            candidate["terminal_box"], candidate["terminal_box_velocity"],
                            geometry.start[1], time)
                        forecast_scores.append(route_score(
                            layout_seed, forecast, report["task_variant"],
                            candidate["terminal_box_heading"], second_target=second,
                            retrieval_geometry="conveyor"))
                    candidate["projected_conveyor_clearance"] = min(forecast_scores)
                scripted = first["scripted_b"]
                candidate["scripted_route_score"] = (
                    -float(scripted["steps"]) if scripted["success"] else -1e6)
                candidate["probe_rate"] = float(np.mean([
                    row[outcome_key]["success"] for row in rows[:probe_trials]]))
                candidate["evaluation_rate"] = float(np.mean([
                    row[outcome_key]["success"] for row in rows[probe_trials:]]))
                for row in rows[probe_trials:]:
                    outcome = row[outcome_key]
                    if outcome["success"]:
                        failure_statuses["success"] += 1
                    elif outcome["status"] == "timeout":
                        phase = "after_pickup" if outcome.get("grasp_events", 0) else "before_pickup"
                        failure_statuses[f"timeout_{phase}"] += 1
                    else:
                        failure_statuses[outcome["status"]] += 1
            candidates.append(candidate)
        selected = {}
        for budget in budgets:
            pool = candidates[:budget]
            selected[str(budget)] = {}
            for method in METHODS:
                item = pool[choose(pool, method)]
                selected[str(budget)][method] = {
                    "a_sample": item["a_sample"], "a_success": item["a_success"],
                    "evaluation_rate": item["evaluation_rate"]}
        layouts.append({"layout_seed": layout_seed, "candidates": candidates,
                        "selected": selected})
    rates = {str(budget): {method: float(np.mean([
        row["selected"][str(budget)][method]["evaluation_rate"] for row in layouts]))
        for method in METHODS} for budget in budgets}
    rng = np.random.default_rng(2030)
    final_budget = max(budgets)
    gains = {f"b_probe_oracle_minus_{baseline}": paired_difference(
        layouts, final_budget, "b_probe_oracle", baseline, rng)
        for baseline in BASELINES}
    # The threshold is intentionally demanding: a useful oracle should beat
    # every prespecified simple rule, not merely the unsteered first choice.
    compelling = all(gain["mean"] >= 0.05
                     and gain["layout_bootstrap_95_interval"][0] > 0
                     for gain in gains.values())
    state_only_compelling = all(
        gains[f"b_probe_oracle_minus_{method}"]["mean"] >= 0.05
        and gains[f"b_probe_oracle_minus_{method}"]["layout_bootstrap_95_interval"][0] > 0
        for method in STATE_ONLY_BASELINES)
    crossfit = crossfit_probe_curve(grouped, layouts, final_budget, outcome_key)
    seven_probe_gains = crossfit["seven_probe_oracle_minus_baselines"]
    def seven_probe_passes(methods: tuple[str, ...]) -> bool:
        return all(seven_probe_gains[method]["mean"] >= 0.05
                   and seven_probe_gains[method]["layout_bootstrap_95_interval"][0] > 0
                   for method in methods)
    return {"task_variant": report["task_variant"], "split": report["split"],
            "b_checkpoint": report.get("b_checkpoint", "scripted"),
            "outcome_key": outcome_key,
            "b_action_budget": report["b_action_budget"],
            "collision_filter": report["collision_filter"],
            "dual_retrieval": bool(report.get("dual_retrieval", False)),
            "retrieval_geometry": report.get("retrieval_geometry", "far"),
            "branch_scope": report.get("branch_scope"),
            "shared_a_prefix_steps": report.get("shared_a_prefix_steps"),
            "layouts": len(layouts), "layout_seeds": sorted(grouped),
            "a_candidates_per_layout": min(len(samples) for samples in grouped.values()),
            "probe_b_trials_per_candidate": probe_trials,
            "independent_b_trials_per_candidate": len(next(iter(next(iter(grouped.values())).values()))) - probe_trials,
            "candidate_budgets": list(budgets), "chain_success_by_budget": rates,
            "paired_gains_at_max_budget": gains,
            "independent_trial_statuses_after_successful_a": dict(failure_statuses),
            "go_criterion": f"{probe_trials}-probe oracle gains >=5 points with positive layout-bootstrap lower bound versus every prespecified geometric and scripted-route baseline",
            "go_criterion_met": compelling,
            "state_only_go_criterion": f"{probe_trials}-probe oracle gains >=5 points with positive layout-bootstrap lower bound versus every state-only rule, including projected belt clearance; scripted B rollout is an expensive simulation reference",
            "state_only_go_criterion_met": state_only_compelling,
            "seven_probe_go_criterion": "seven-probe crossfit oracle gains >=5 points with positive layout-bootstrap lower bound versus every prespecified geometric and scripted-route baseline",
            "seven_probe_go_criterion_met": seven_probe_passes(BASELINES),
            "seven_probe_state_only_go_criterion": "seven-probe crossfit oracle gains >=5 points with positive layout-bootstrap lower bound versus every state-only rule",
            "seven_probe_state_only_go_criterion_met": seven_probe_passes(STATE_ONLY_BASELINES),
            "crossfit_probe_budget": crossfit,
            "hindsight_note": "hindsight_max ranks with evaluation outcomes and is only an optimistic diagnostic",
            "layout_results": layouts}


def save_plot(result: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = {"first_a_success": "First A success", "leftmost_box": "Leftmost box",
              "rightmost_box": "Rightmost box", "upper_box": "Upper box",
              "lower_box": "Lower box",
              "farthest_from_lane": "Farthest from lane",
              "same_first_dock_side": "Same side as first dock",
              "opposite_first_dock_side": "Opposite first dock",
              "same_first_target_side": "Same side as first target",
              "opposite_first_target_side": "Opposite first target",
              "closest_robot_to_target": "Closest robot to target",
              "robot_facing_target": "Robot facing target",
              "dock_pose_clearance": "Dock pose clearance",
              "projected_conveyor_clearance": "Projected belt clearance",
              "nominal_route_clearance": "Nominal route clearance",
              "best_route_clearance": "Best nominal route clearance",
              "mean_route_clearance": "Mean route clearance",
              "scripted_teacher_fastest": "Fastest scripted B route",
              "b_probe_oracle": f"{result['probe_b_trials_per_candidate']}-probe B oracle",
              "hindsight_max": "Hindsight ceiling*"}
    fig, ax = plt.subplots(figsize=(8, 4.8))
    budgets = result["candidate_budgets"]
    shown = ("first_a_success", "same_first_dock_side", "rightmost_box",
             "closest_robot_to_target", "robot_facing_target",
             "dock_pose_clearance",
             "projected_conveyor_clearance",
             "nominal_route_clearance", "best_route_clearance",
             "scripted_teacher_fastest", "b_probe_oracle", "hindsight_max")
    for method in shown:
        ax.plot(budgets, [result["chain_success_by_budget"][str(budget)][method]
                          for budget in budgets], marker="o", label=labels[method])
    ax.set(xlabel="A candidate budget",
           ylabel=f"Independent A → {result['outcome_key'].replace('_', ' ')} chain success",
           ylim=(0, 1), xticks=budgets,
           title=f"{result['task_variant']} oracle headroom ({result['layouts']} layouts, {result['b_action_budget']} steps)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="lower right")
    ax.text(0.02, 0.02, "*Hindsight uses evaluation outcomes; optimistic only",
            transform=ax.transAxes, fontsize=8, color="dimgray")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_crossfit_plot(result: dict, path: Path) -> None:
    """Show independent B success as the number of oracle probes grows."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    crossfit = result["crossfit_probe_budget"]
    counts = crossfit["probe_counts"]
    rates = crossfit["independent_evaluation_rate_by_probe_count"]
    baselines = crossfit["baseline_rates_on_same_folds"]
    strongest = max(STATE_ONLY_BASELINES, key=lambda name: baselines[name])
    fig, ax = plt.subplots(figsize=(7, 4.4))
    ax.plot(counts, [rates[str(count)] for count in counts], marker="o",
            linewidth=2, label="B-probe oracle")
    ax.axhline(baselines[strongest], color="tab:orange", linestyle="--",
               label=f"Best state rule: {strongest.replace('_', ' ')}")
    ax.axhline(baselines["first_a_success"], color="tab:gray", linestyle=":",
               label="First successful A continuation")
    ax.set(xlabel="B probes per A continuation",
           ylabel="Held-out A → B chain success", ylim=(0, 1), xticks=counts,
           title=f"Shared-prefix selection ({result['layouts']} layouts, 8 A continuations)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--probe-trials", type=int, default=4)
    parser.add_argument("--candidate-budgets", type=int, nargs="+",
                        default=[1, 2, 4, 6])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plot", type=Path)
    parser.add_argument("--crossfit-plot", type=Path)
    args = parser.parse_args()
    result = analyze(json.loads(args.input.read_text()), args.probe_trials,
                     tuple(args.candidate_budgets))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    if args.plot:
        save_plot(result, args.plot)
    if args.crossfit_plot:
        save_crossfit_plot(result, args.crossfit_plot)
    print(json.dumps({key: value for key, value in result.items() if key != "layout_results"}, indent=2))


if __name__ == "__main__":
    main()
