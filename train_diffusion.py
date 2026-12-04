"""Train a PyTorch diffusion policy for all of Skill A's actions."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from diffusion_policy import SkillADiffusion


ROOT = Path(__file__).resolve().parent
PREPARED = ROOT / "data" / "prepared"
CHECKPOINT = ROOT / "data" / "models" / "skill_a_diffusion.pt"


def action_windows(path: Path, action_dim: int = 3) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    with np.load(path) as data:
        observations = torch.from_numpy(data["observations"].copy())
        movements = data["actions"]
        if action_dim == 2:
            actions = torch.from_numpy(movements.copy())
        elif action_dim == 3:
            grasp = data["grasp_target"][..., None]
            actions = torch.from_numpy(np.concatenate((movements, grasp), axis=-1))
        else:
            raise ValueError("action_dim must be 2 or 3")
        mask = torch.from_numpy(data["action_mask"].copy())
    return observations, actions, mask


def choose_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def train(prepared_dir: Path, checkpoint: Path,
          epochs: int = 40, batch_size: int = 256, hidden: int = 256,
          diffusion_steps: int = 50, learning_rate: float = 1e-3,
          seed: int = 0, device_name: str = "auto", action_dim: int = 3) -> dict:
    torch.manual_seed(seed)
    observations, actions, masks = action_windows(prepared_dir / "train.npz", action_dim)
    val_observations, val_actions, val_masks = action_windows(prepared_dir / "val.npz", action_dim)
    if not len(observations) or not len(val_observations):
        raise ValueError("train and validation need action windows")
    manifest = json.loads((prepared_dir / "manifest.json").read_text())
    normalizer = json.loads((prepared_dir / "normalization.json").read_text())
    model = SkillADiffusion(manifest["observation_horizon"],
                           manifest["prediction_horizon"], hidden, diffusion_steps, action_dim,
                           observations.shape[-1])
    device = choose_device(device_name)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    loader = DataLoader(TensorDataset(observations, actions, masks), batch_size=batch_size,
                        shuffle=True, generator=torch.Generator().manual_seed(seed))
    validation_loader = DataLoader(TensorDataset(val_observations, val_actions, val_masks),
                                   batch_size=batch_size, shuffle=False)
    best_validation = float("inf")
    best_epoch = 0
    history = []
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, epochs + 1):
        model.train()
        train_losses = []
        for obs_batch, action_batch, mask_batch in loader:
            obs_batch, action_batch = obs_batch.to(device), action_batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = model.loss(obs_batch, action_batch, mask_batch.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_losses.append(loss.item())
        model.eval()
        val_losses = []
        with torch.no_grad():
            for obs_batch, action_batch, mask_batch in validation_loader:
                val_losses.append(model.loss(obs_batch.to(device), action_batch.to(device),
                                             mask_batch.to(device)).item())
        train_loss, val_loss = float(np.mean(train_losses)), float(np.mean(val_losses))
        history.append({"epoch": epoch, "train_loss": train_loss,
                        "validation_loss": val_loss})
        print(f"epoch {epoch:3d}: train={train_loss:.4f} val={val_loss:.4f}", flush=True)
        if val_loss < best_validation:
            best_validation, best_epoch = val_loss, epoch
            torch.save({"model": model.state_dict(),
                        "config": {"observation_horizon": model.observation_horizon,
                                   "prediction_horizon": model.prediction_horizon,
                                   "hidden": hidden, "diffusion_steps": diffusion_steps,
                                   "action_dim": action_dim,
                                   "observation_dim": model.observation_dim,
                                   "action_kind": manifest.get("action_kind", "movement"),
                                   "task_variant": manifest.get("task_variant", "route"),
                                   "execution_horizon": manifest["execution_horizon"]},
                        "normalizer": normalizer,
                        "best_epoch": epoch}, checkpoint)
    report = {"train_windows": len(observations), "val_windows": len(val_observations),
              "best_validation_loss": best_validation, "best_epoch": best_epoch,
              "history": history, "checkpoint": str(checkpoint), "device": str(device)}
    (checkpoint.parent / f"{checkpoint.stem}_training_history.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-dir", type=Path, default=PREPARED)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--diffusion-steps", type=int, default=50)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "mps", "cuda"))
    parser.add_argument("--action-dim", type=int, choices=(2, 3), default=3,
                        help="2 for grasped-box transport; 3 for complete Skill A")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.hidden, args.diffusion_steps) < 1:
        parser.error("training parameters must be positive")
    report = train(args.prepared_dir, args.checkpoint,
                   args.epochs, args.batch_size, args.hidden, args.diffusion_steps,
                   args.learning_rate, args.seed, args.device, args.action_dim)
    print(f"Best checkpoint: {report['checkpoint']} (epoch {report['best_epoch']})")


if __name__ == "__main__":
    main()
