"""Print the main results from the committed experiment JSON files."""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
REPORTS = (
    ("Terminal-state scorer", "online_final_chunk_confirm1201_1320.json",
     "learned_scorer", "scorer_paired_gains"),
    ("Analytic-preview chunk critic", "online_chunk_critic_confirm1321_1440.json",
     "chunk_critic", "chunk_critic_paired_gains"),
)


def percent(rate: float) -> str:
    # Avoid binary floating-point ties such as 63.75 displaying as 63.7.
    return f"{rate * 100 + 1e-9:.1f}%"


def main() -> None:
    for name, filename, method, gains_key in REPORTS:
        report = json.loads((ROOT / "data/models" / filename).read_text())
        summary = report["summary"]
        rates = summary["chain_success_rates"]
        gain = summary[gains_key]["projected_conveyor_clearance"]
        low, high = gain["layout_bootstrap_95_interval"]
        print(f"{name} ({summary['layout_count']} layouts)")
        print(f"  Unsteered: {percent(rates['unsteered'])}")
        print(f"  Geometry rule: {percent(rates['projected_conveyor_clearance'])}")
        print(f"  Learned selector: {percent(rates[method])}")
        print(f"  Paired gain: {gain['mean'] * 100:+.1f} points "
              f"(95% layout-bootstrap interval {low * 100:+.1f} to {high * 100:+.1f})")


if __name__ == "__main__":
    main()
