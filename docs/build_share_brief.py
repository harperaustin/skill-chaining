"""Build the self-contained research brief PDF and JPG from saved experiment plots."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
DEMO = ROOT / "demo"
PDF = DOCS / "skill_chaining_research_brief.pdf"
JPG = DOCS / "skill_chaining_research_brief.jpg"

INK = "#18243A"
MUTED = "#52617A"
BLUE = "#235F9C"
GREEN = "#217C5A"
RED = "#B23D3D"
PURPLE = "#7D529C"


def rounded_box(fig, x, y, width, height, fill, edge="none", radius=0.008):
    patch = FancyBboxPatch(
        (x, y), width, height,
        boxstyle=f"round,pad=0.001,rounding_size={radius}",
        transform=fig.transFigure, linewidth=1,
        edgecolor=edge, facecolor=fill, zorder=0,
    )
    fig.patches.append(patch)


def label(fig, x, y, text, size=12, color=INK, weight="normal", **kwargs):
    fig.text(x, y, text, fontsize=size, color=color, fontweight=weight,
             fontfamily="DejaVu Sans", transform=fig.transFigure,
             va="top", **kwargs)


def image_axes(fig, box, path, crop=None):
    ax = fig.add_axes(box, zorder=2)
    image = Image.open(path).convert("RGB")
    if crop:
        image = image.crop(crop)
    ax.imshow(image)
    ax.axis("off")
    return ax


def main():
    plt.rcParams.update({"pdf.fonttype": 42, "font.family": "DejaVu Sans"})
    fig = plt.figure(figsize=(16, 9), facecolor="#F5F7FB")

    # The same composition is exported to both a vector PDF and a Slack-ready JPG.
    rounded_box(fig, 0.0, 0.895, 1.0, 0.105, INK, radius=0.001)
    label(fig, 0.035, 0.974, "DOWNSTREAM-AWARE STEERING OF A DIFFUSION SKILL",
          size=23, color="white", weight="bold")
    label(fig, 0.037, 0.923, "Research update  |  2D robot skill chaining proof of concept",
          size=11, color="#DCE8F4")

    rounded_box(fig, 0.025, 0.067, 0.375, 0.805, "white", edge="#DBE2EC")
    label(fig, 0.045, 0.842, "THE TASK", 11, BLUE, "bold")
    label(fig, 0.045, 0.807, "Skill A carries and parks a red box.", 13, INK, "bold")
    label(fig, 0.045, 0.772, "Its final orientation sets the direction of a", 11.5, MUTED)
    label(fig, 0.045, 0.745, "moving conveyor obstacle. Learned Skill B", 11.5, MUTED)
    label(fig, 0.045, 0.718, "then retrieves and delivers two purple objects.", 11.5, MUTED)
    label(fig, 0.045, 0.691, "A can park successfully and still make B fail.", 11.5, MUTED)

    rounded_box(fig, 0.045, 0.521, 0.335, 0.125, "#EDF3FA")
    label(fig, 0.059, 0.627, "WHAT IS STEERED", 10.5, BLUE, "bold")
    label(fig, 0.059, 0.593, "After a shared 32-action A prefix, choose one", 11, INK)
    label(fig, 0.059, 0.566, "of 8 sampled final 8-action chunks.", 11, INK)
    label(fig, 0.059, 0.539, "Only the selected chunk executes.", 11, INK)

    label(fig, 0.045, 0.490, "CHAIN SUCCESS ON 120 NEW LAYOUTS", 10.5, BLUE, "bold")
    cards = [
        (0.045, "62.3%", "Unsteered", MUTED),
        (0.158, "68.8%", "Geometry rule", "#947A26"),
        (0.271, "73.3%", "Chunk critic", PURPLE),
    ]
    for x, number, name, color in cards:
        rounded_box(fig, x, 0.365, 0.105, 0.102, "#F3F6FA")
        label(fig, x + 0.009, 0.456, number, 19, color, "bold")
        label(fig, x + 0.009, 0.398, name, 9.5, INK)

    label(fig, 0.045, 0.339, "+4.6 percentage points vs geometry", 13, GREEN, "bold")
    label(fig, 0.045, 0.307, "95% layout-bootstrap interval: +0.4 to +8.8 points.",
          10.5, MUTED)
    label(fig, 0.045, 0.280, "A success: critic 97.5%, geometry rule 98.3%.",
          10.5, MUTED)

    label(fig, 0.045, 0.236, "INTERPRETATION AND LIMITS", 10.5, BLUE, "bold")
    label(fig, 0.045, 0.203, "The critic scores proposed A actions before", 10.5, INK)
    label(fig, 0.045, 0.178, "candidate simulation or B rollout, using analytic", 10.5, INK)
    label(fig, 0.045, 0.153, "geometry estimates. Raw actions alone were weak.", 10.5, INK)
    label(fig, 0.045, 0.117, "Earlier mid-skill steering remains inconclusive.",
          10.5, RED, "bold")

    # Draw the measured comparison directly in the document at a readable size.
    rounded_box(fig, 0.42, 0.515, 0.555, 0.357, "white", edge="#DBE2EC")
    label(fig, 0.438, 0.850, "CHAIN SUCCESS BY FINAL-CHUNK SELECTOR",
          11, BLUE, "bold")
    ax = fig.add_axes([0.55, 0.547, 0.397, 0.265], zorder=2)
    names = ["Unsteered", "Geometry rule", "Terminal scorer", "Chunk critic"]
    values = [62.3, 68.8, 72.5, 73.3]
    colors = [MUTED, "#C3A840", "#36A777", PURPLE]
    bars = ax.barh(range(4), values, color=colors, height=0.64)
    ax.set_xlim(0, 85)
    ax.set_yticks(range(4), names, fontsize=11, color=INK)
    ax.invert_yaxis()
    ax.set_xticks([0, 20, 40, 60, 80], ["0", "20", "40", "60", "80%"])
    ax.tick_params(axis="x", labelsize=9, colors=MUTED, length=0)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", alpha=0.12)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for bar, value in zip(bars, values):
        ax.text(value + 1, bar.get_y() + bar.get_height() / 2,
                f"{value:.1f}%", va="center", fontsize=11, fontweight="bold", color=INK)

    label(fig, 0.432, 0.495,
          "MATCHED EXAMPLE  |  Same layout and B trial; Skill A succeeds in both",
          10.5, BLUE, "bold")
    rounded_box(fig, 0.42, 0.067, 0.267, 0.407, "white", edge="#DBE2EC")
    rounded_box(fig, 0.706, 0.067, 0.269, 0.407, "white", edge="#DBE2EC")

    label(fig, 0.438, 0.455, "CHUNK CRITIC", 10.5, GREEN, "bold")
    label(fig, 0.438, 0.429, "A succeeds  |  B succeeds", 10.5, INK)
    label(fig, 0.724, 0.455, "GEOMETRY RULE", 10.5, RED, "bold")
    label(fig, 0.724, 0.429, "A succeeds  |  B fails", 10.5, INK)

    # Crop to the actual workspace so trajectories remain legible in the brief.
    crop = (260, 195, 960, 690)
    image_axes(fig, [0.446, 0.082, 0.214, 0.335],
               DEMO / "online_final_chunk_layout1321_b0_chunk_critic_success.png", crop)
    image_axes(fig, [0.733, 0.082, 0.214, 0.335],
               DEMO / "online_final_chunk_layout1321_b0_projected_conveyor_clearance_failure.png", crop)

    label(fig, 0.025, 0.048,
          "Source: online_chunk_critic_confirm1321_1440.json  |  120 layouts x 4 B trials  |  "
          "Frozen diffusion A; learned waypoint-diffusion B; fixed low-level servo.",
          8.5, MUTED)

    fig.savefig(PDF, format="pdf", facecolor=fig.get_facecolor())
    png = DOCS / "skill_chaining_research_brief.png"
    fig.savefig(png, format="png", dpi=160, facecolor=fig.get_facecolor())
    Image.open(png).convert("RGB").save(JPG, format="JPEG", quality=92,
                                         subsampling=0, optimize=True)
    png.unlink()
    plt.close(fig)
    print(PDF)
    print(JPG)


if __name__ == "__main__":
    main()
