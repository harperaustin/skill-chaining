"""Replay two A chunk continuations from one prefix against the same B seed."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
import torch

from environment import Action, Environment
from evaluate_b_diffusion import load_b_policy
from evaluate_dual_retrieval import run_dual_b
from evaluate_transport import (execute_transport_chunk, load_policy,
                                sample_transport_chunk)
from transport_skill import handoff_to_b, setup_grasp
from visualize import save_gif, save_plot


ROOT = Path(__file__).resolve().parent
EXAMPLES = {"success": (509, 2, 5), "failure": (509, 1, 5)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=EXAMPLES, default="success")
    parser.add_argument("--layout", type=int, help="override the example layout seed")
    parser.add_argument("--branch", type=int, help="override the A continuation index")
    parser.add_argument("--b-sample", type=int, help="override the B trial index")
    parser.add_argument("--prefix-steps", type=int, default=16)
    parser.add_argument("--branch-scope", choices=("continuation", "next_chunk"),
                        default="continuation")
    parser.add_argument("--b-checkpoint", type=Path,
                        help="use learned B instead of the scripted teacher")
    parser.add_argument("--gif", action="store_true")
    args = parser.parse_args()
    layout, branch, b_sample = EXAMPLES[args.case]
    layout = args.layout if args.layout is not None else layout
    branch = args.branch if args.branch is not None else branch
    b_sample = args.b_sample if args.b_sample is not None else b_sample
    if not 0 <= args.prefix_steps < 40 or args.prefix_steps % 8:
        parser.error("prefix steps must be a multiple of eight below 40")
    device = torch.device("cpu")
    a_model, a_saved = load_policy(
        ROOT / "data/models/transport_eight_bay_diffusion.pt", device)
    b_model, b_saved = (load_b_policy(args.b_checkpoint, device)
                        if args.b_checkpoint else (None, {}))
    a_seed = int(np.random.SeedSequence([layout, 0, 61021]).generate_state(1)[0])
    torch.manual_seed(a_seed)
    env = Environment(layout, rollout_seed=a_seed, retrieval_mode=True,
                      task_variant="oriented_box", parking_layout="eight",
                      retrieval_geometry="conveyor", conveyor_speed=0.017,
                      conveyor_mode="orientation")
    setup_grasp(env)
    transport_start = len(env.frames) - 1
    for _ in range(args.prefix_steps // 8):
        chunk = sample_transport_chunk(a_model, a_saved, env, transport_start, device)
        status, applied = execute_transport_chunk(env, a_saved, chunk, 8)
        if status != "success" or applied != 8:
            raise RuntimeError(f"shared A prefix failed: {status}")
    branch_seed = int(np.random.SeedSequence([layout, args.prefix_steps, branch, 7711])
                      .generate_state(1)[0])
    torch.manual_seed(branch_seed)
    for chunk_index in range((40 - args.prefix_steps) // 8):
        if args.branch_scope == "next_chunk" and chunk_index == 1:
            common_seed = int(np.random.SeedSequence([
                layout, args.prefix_steps, 8811]).generate_state(1)[0])
            torch.manual_seed(common_seed)
        chunk = sample_transport_chunk(a_model, a_saved, env, transport_start, device)
        status, applied = execute_transport_chunk(env, a_saved, chunk, 8)
        if status != "success" or applied != 8:
            raise RuntimeError(f"A continuation failed: {status}")
    handoff_to_b(env)
    a_success = env.parking_bay_success()
    if not a_success:
        raise RuntimeError("A continuation missed its parking bay")
    env.step(Action((0.0, 0.0), "start_conveyor"), "B_start_conveyor")
    b_seed = int(np.random.SeedSequence([layout, b_sample, 61023])
                 .generate_state(1)[0])
    result = run_dual_b(env, b_model, b_saved, b_seed, device, 400,
                        "wall_only" if b_model is not None else False)
    label = "learned" if b_model is not None else "scripted"
    suffix = (f"{args.case}_layout{layout}_branch{branch}_b{b_sample}"
              f"_prefix{args.prefix_steps}_{args.branch_scope}"
              if any(value is not None for value in
                     (args.layout, args.branch, args.b_sample))
              or args.prefix_steps != 16 or args.branch_scope != "continuation"
              else args.case)
    stem = ROOT / "demo" / f"conveyor_shared_prefix_{label}_{suffix}"
    stem.parent.mkdir(exist_ok=True)
    save_plot(env, stem.with_suffix(".png"), a_success, result["success"])
    if args.gif:
        save_gif(env, stem.with_suffix(".gif"), result["success"])
    print(f"A success: {a_success}; B success: {result['success']} ({result['status']})")
    print(stem.with_suffix(".png"))


if __name__ == "__main__":
    main()
