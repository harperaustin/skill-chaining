"""Static trajectory plot and optional animation of the recorded transitions."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Circle, Polygon, Rectangle
import numpy as np

from environment import Environment, Frame


def _payload_vertices(center, heading: float, env: Environment) -> np.ndarray:
    point = np.asarray(center, dtype=float)
    along = np.array([np.cos(heading), np.sin(heading)]) * env.payload_half_length
    across = np.array([-np.sin(heading), np.cos(heading)]) * env.payload_half_width
    return np.asarray([point - along - across, point + along - across,
                       point + along + across, point - along + across])


def _box_vertices(center, heading: float, env: Environment) -> np.ndarray:
    point = np.asarray(center, dtype=float)
    along = np.array([np.cos(heading), np.sin(heading)]) * env.oriented_box_half_length
    across = np.array([-np.sin(heading), np.cos(heading)]) * env.oriented_box_half_width
    return np.asarray([point - along - across, point + along - across,
                       point + along + across, point - along + across])


def _setup(ax, env: Environment, show_dropoff: bool = True):
    ax.set(xlim=(0, env.width), ylim=(0, env.height), aspect="equal", xlabel="x", ylabel="y")
    ax.set_xticks(range(0, 11, 2))
    ax.set_yticks(range(0, 11, 2))
    ax.grid(alpha=0.2)
    ax.add_patch(Rectangle((0, 0), env.width, env.height, fill=False, lw=2, color="black"))
    for lower, upper in env.obstacles:
        ax.add_patch(Rectangle(lower, upper[0] - lower[0], upper[1] - lower[1],
                               color="dimgray", alpha=0.75))
    if env.retrieval_mode and show_dropoff:
        if env.task_variant == "service_bay":
            ax.add_patch(Circle(env.dropoff, env.service_pad_radius,
                                fill=False, ec="tab:orange", ls="--", lw=1.5,
                                label="drop-off work area"))
        ax.add_patch(Circle(env.dropoff, 0.12, fill=False, ec="tab:orange", lw=2))
        if env.task_variant in ("fixed_manipulation", "oriented_box"):
            ax.add_patch(Rectangle((env.dropoff[0] - env.payload_half_length,
                                    env.dropoff[1] - env.payload_half_width),
                                   2 * env.payload_half_length, 2 * env.payload_half_width,
                                   fill=False, ec="tab:orange", ls=":", lw=1.3,
                                   label="fixed dock pose"))


def _plot_phase_runs(ax, frames: list[Frame], phase: str, field: str,
                     color: str, label: str, **style) -> None:
    """Keep separate visits to a phase from acquiring false connecting paths."""
    run = []
    labeled = False
    for frame in [*frames, None]:
        if frame is not None and frame.phase == phase:
            run.append(getattr(frame, field))
        elif run:
            points = np.asarray(run)
            ax.plot(points[:, 0], points[:, 1], color=color,
                    label=label if not labeled else None, **style)
            labeled = True
            run = []


def save_plot(env: Environment, path: str | Path, a_success: bool, b_success: bool) -> None:
    fig, ax = plt.subplots(figsize=(9, 7))
    _setup(ax, env)
    frames = env.frames
    if frames[0].secondary_target is not None:
        for dock, label in ((frames[0].dropoff, "first fixed dock"),
                            (frames[0].secondary_dropoff, "second fixed dock")):
            ax.add_patch(Circle(dock, 0.12, fill=False, ec="tab:orange",
                                lw=1.5, label=label))
        ax.add_patch(Polygon(_payload_vertices(frames[0].secondary_target, 0.0, env),
                             fill=False, ec="purple", ls=":", label="second target start"))
    learned_b = any(frame.phase.startswith("B_learned") for frame in frames)
    if env.retrieval_mode and not learned_b:
        from retrieval_skill import retrieval_waypoints
        outbound, inbound = retrieval_waypoints(env, np.asarray(frames[0].target),
                                                getattr(env, "b_route_offsets", (1.0, 1.0)))
        approach_route = np.vstack([env.start, *outbound])
        return_route = np.vstack([frames[0].target, *inbound])
        ax.plot(approach_route[:, 0], approach_route[:, 1], color="tab:green",
                lw=1, ls=":", alpha=0.6, label="B outbound route")
        ax.plot(return_route[:, 0], return_route[:, 1], color="tab:purple",
                lw=1, ls=":", alpha=0.6, label="B return route")
    elif not env.retrieval_mode:
        ax.plot([env.start[0], env.target[0]], [env.start[1], env.target[1]],
                color="gray", lw=1, ls=":", label="straight B route")
    for phase, color, label in (("A", "tab:blue", "robot during A"),
                                ("setup", "tab:gray", "robot during setup"),
                                ("transport", "tab:blue", "robot during transport"),
                                ("handoff", "tab:orange", "robot during handoff"),
                                ("B_return", "tab:orange", "robot between retrievals"),
                                ("B", "tab:green", "robot during B"),
                                ("B_approach", "tab:green", "robot outbound"),
                                ("B_carry", "tab:purple", "robot carrying target"),
                                ("B_learned_approach", "tab:green", "learned B outbound"),
                                ("B_learned_carry", "tab:purple", "learned B carrying")):
        _plot_phase_runs(ax, frames, phase, "robot", color, label, lw=1.6)
    box_points = np.array([f.box for f in frames if f.phase in ("A", "transport")])
    if len(box_points):
        box_label = "box during transport" if any(f.phase == "transport" for f in frames) else "box during A"
        ax.plot(box_points[:, 0], box_points[:, 1], color="red", lw=2, ls="--", label=box_label)
    if env.retrieval_geometry == "conveyor":
        belt_points = np.asarray([frame.box for frame in frames
                                  if frame.conveyor_enabled])
        if len(belt_points) > 1:
            ax.plot(belt_points[:, 0], belt_points[:, 1], color="darkred",
                    lw=1.5, alpha=0.8, label="box moving during B")
    initial_box = frames[0].box
    if env.task_variant == "oriented_box":
        ax.add_patch(Polygon(_box_vertices(initial_box, frames[0].box_heading, env),
                             fill=False, ls=":", ec="red"))
        ax.add_patch(Polygon(_box_vertices(env.box, env.box_heading, env),
                             fc="red", alpha=0.75))
    else:
        ax.add_patch(Rectangle((initial_box[0] - env.box_half_size, initial_box[1] - env.box_half_size),
                               2 * env.box_half_size, 2 * env.box_half_size, fill=False, ls=":", ec="red"))
        ax.add_patch(Rectangle((env.box[0] - env.box_half_size, env.box[1] - env.box_half_size),
                               2 * env.box_half_size, 2 * env.box_half_size, fc="red", alpha=0.75))
    if env.task_variant == "mobile_dock":
        ax.plot([env.box[0], env.dropoff[0]], [env.box[1], env.dropoff[1]],
                color="tab:orange", lw=1, ls=":", label="box-relative dock")
    ax.add_patch(Circle(env.robot, env.robot_radius, color="tab:blue"))
    if env.task_variant in ("fixed_manipulation", "oriented_box"):
        ax.add_patch(Polygon(_payload_vertices(env.target, env.target_heading, env),
                             color="purple"))
    else:
        ax.add_patch(Circle(env.target, env.target_radius, color="purple"))
    if env.retrieval_mode:
        if env.delivered_target is not None:
            ax.add_patch(Polygon(_payload_vertices(env.delivered_target, 0.0, env),
                                 color="purple", alpha=0.45, label="first target delivered"))
        if env.task_variant in ("fixed_manipulation", "oriented_box"):
            ax.add_patch(Polygon(_payload_vertices(frames[0].target,
                                                   frames[0].target_heading, env),
                                 fill=False, ec="purple", ls="--"))
        else:
            ax.add_patch(Circle(frames[0].target, env.target_radius, fill=False,
                                ec="purple", ls="--"))
        for phase in ("B_carry", "B_learned_carry"):
            _plot_phase_runs(ax, frames, phase, "target", "purple",
                             "target movement", lw=1.5, ls="--")
    ax.plot(*env.start, marker="o", ms=5, color="black", label="start")
    ax.set_title(f"Skill A: {a_success}   Skill B: {b_success}   Chain: {a_success and b_success}")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_gif(env: Environment, path: str | Path, b_success: bool | None = None) -> None:
    fig, ax = plt.subplots(figsize=(6, 6))
    mobile_dock = env.task_variant == "mobile_dock"
    _setup(ax, env, show_dropoff=not mobile_dock)
    dock_marker = Circle(env.frames[0].dropoff, 0.12, fill=False, ec="tab:orange", lw=2) if mobile_dock else None
    if dock_marker is not None:
        ax.add_patch(dock_marker)
    target = (Polygon(_payload_vertices(env.frames[0].target,
                                        env.frames[0].target_heading, env), color="purple")
              if env.task_variant in ("fixed_manipulation", "oriented_box") else
              Circle(env.frames[0].target, env.target_radius, color="purple"))
    ax.add_patch(target)
    secondary = None
    delivered = None
    if env.frames[0].secondary_target is not None:
        first_dock = Circle(env.frames[0].dropoff, 0.12, fill=False,
                            ec="tab:orange", lw=1.5)
        ax.add_patch(first_dock)
        secondary = Polygon(_payload_vertices(env.frames[0].secondary_target, 0.0, env),
                            color="purple", alpha=0.5)
        delivered = Polygon(_payload_vertices(env.frames[0].dropoff, 0.0, env),
                            color="purple", alpha=0.45)
        delivered.set_visible(False)
        ax.add_patch(secondary)
        ax.add_patch(delivered)
    robot = Circle(env.frames[0].robot, env.robot_radius, color="tab:blue")
    box = (Polygon(_box_vertices(env.frames[0].box,
                                 env.frames[0].box_heading, env), color="red")
           if env.task_variant == "oriented_box" else
           Rectangle((env.frames[0].box[0] - env.box_half_size,
                      env.frames[0].box[1] - env.box_half_size),
                     2 * env.box_half_size, 2 * env.box_half_size, color="red"))
    ax.add_patch(robot)
    ax.add_patch(box)
    trail, = ax.plot([], [], color="tab:blue", lw=1.5)
    frames = env.frames

    def update(index: int):
        frame: Frame = frames[index]
        robot.center = frame.robot
        if env.task_variant in ("fixed_manipulation", "oriented_box"):
            target.set_xy(_payload_vertices(frame.target, frame.target_heading, env))
        else:
            target.center = frame.target
        if env.task_variant == "oriented_box":
            box.set_xy(_box_vertices(frame.box, frame.box_heading, env))
        else:
            box.set_xy((frame.box[0] - env.box_half_size, frame.box[1] - env.box_half_size))
        if dock_marker is not None:
            dock_marker.center = frame.dropoff
        if secondary is not None:
            secondary.set_visible(frame.secondary_target is not None)
            if frame.secondary_target is not None:
                secondary.set_xy(_payload_vertices(frame.secondary_target, 0.0, env))
            delivered.set_visible(frame.delivered_target is not None)
            if frame.delivered_target is not None:
                delivered.set_xy(_payload_vertices(frame.delivered_target, 0.0, env))
        points = np.array([f.robot for f in frames[:index + 1]])
        trail.set_data(points[:, 0], points[:, 1])
        phase_title = {
            "initial": "Initial state", "setup": "Skill A: approach and grasp box",
            "transport": "Skill A: carry box", "handoff": "Skill A: release and return",
            "B_learned_approach": "Learned B: approach target",
            "B_learned_grasp": "Learned B: grasp target",
            "B_learned_carry": "Learned B: carry target to dock",
            "B_learned_release": "Learned B: release target",
            "B_approach": "Scripted B: approach target",
            "B_grasp": "Scripted B: grasp target",
            "B_carry": "Scripted B: carry target",
            "B_release": "Scripted B: release target",
        }.get(frame.phase, frame.phase.replace("_", " "))
        if index == len(frames) - 1 and b_success is not None:
            phase_title += " — B success" if b_success else " — B failure"
        ax.set_title(phase_title)
        artists = [robot, box, target, trail]
        if dock_marker is not None:
            artists.append(dock_marker)
        if secondary is not None:
            artists.extend((secondary, delivered))
        return tuple(artists)

    # Subsample displayed frames only; all simulation transitions remain recorded.
    indices = list(range(0, len(frames), 3))
    if indices[-1] != len(frames) - 1:
        indices.append(len(frames) - 1)
    animation = FuncAnimation(fig, update, frames=indices, interval=40, blit=False)
    animation.save(path, writer=PillowWriter(fps=25))
    plt.close(fig)
