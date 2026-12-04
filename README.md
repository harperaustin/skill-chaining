# Downstream-aware steering in a two-skill diffusion chain

This is a compact, shareable copy of the research prototype. It contains the
current 2D task, the frozen PyTorch checkpoints, the final-chunk steering
evaluation, key result files, and matched success/failure animations. The
original development workspace remains separate.

## Start here

- [Quick research summary](docs/research_summary.md): the main result, plots,
  matched animations, and limits in about two pages.
- [Experiment history](docs/experiment_history.md): the intermediate task
  designs, negative results, final results, and unresolved questions.
- [One-page PDF](docs/skill_chaining_research_brief.pdf) and
  [JPG](docs/skill_chaining_research_brief.jpg): ready to share in Slack.

## Task and skills

The seeded, kinematic 2D environment tracks a robot, a long red box, two
purple objects, fixed delivery docks, grasp state, collisions, and workspace
boundaries. Skill A uses a frozen diffusion policy for 40 carried-box movement
actions. A scripted setup grasps the box; a scripted handoff releases it and
returns the robot to B's start. **A succeeds** when the released box is in a
valid parking bay. Its final heading determines whether the box moves up or
down as a conveyor obstacle during B.

Skill B is a separately trained waypoint-diffusion policy with predicted
gripper intent and a fixed-speed, collision-checked movement servo. It
retrieves and delivers both objects from A's actual resulting state. **B
succeeds** only when both deliveries complete. An A success can therefore
lead to either B success or failure.

In the final-chunk experiments, A executes a shared 32-action prefix. Eight
alternative final eight-action chunks are sampled from that state; only one
is executed in the live chain. The unsteered baseline takes the first sample.
The geometry rule uses simulated candidate A terminal states and projected
conveyor clearance. The learned terminal-state scorer also previews candidate
A outcomes, but uses a learned B-success estimate. The learned **chunk critic**
scores the current state and proposed actions *before* candidate simulator
transitions, using an analytic estimate of the resulting box pose and route
geometry. Neither learned selector uses a B rollout at decision time.

## Main evidence

| Final-chunk experiment | Unsteered | Geometry rule | Learned selector | Paired gain over geometry |
| --- | ---: | ---: | ---: | ---: |
| Terminal-state scorer; layouts 1201-1320 | 57.9% | 63.8% | 71.7% | +7.9 points, 95% layout-bootstrap interval +3.3 to +12.3 |
| Analytic-preview chunk critic; layouts 1321-1440 | 62.3% | 68.8% | 73.3% | +4.6 points, interval +0.4 to +8.8 |

Each row uses 120 fresh layouts, eight A candidates per layout, and four
learned-B trials per selected state. The second comparison also measured the
terminal-state scorer at 72.5%; its 0.8-point difference from the chunk
critic was uncertain. The critic's A success was 97.5%, versus 98.3% for the
geometry rule. These gains are about B's downstream outcome, rather than
simply getting A into a parking bay more often.

![Final-chunk selector comparison](demo/online_chunk_critic_confirm1321_1440.png)

**Matched execution, same layout and B seed:** A succeeds in both cases. The
critic's choice lets B complete both deliveries; the geometry rule's choice
leaves B unable to finish.

| Chunk critic: chain succeeds | Geometry rule: B fails |
| --- | --- |
| ![Successful learned-B chain](demo/online_final_chunk_layout1321_b0_chunk_critic_success.gif) | ![Locally successful A followed by failed B](demo/online_final_chunk_layout1321_b0_projected_conveyor_clearance_failure.gif) |

The result is specific to a simplified kinematic task and **the final A
chunk**. Earlier action-24 steering gave a positive but uncertain point
estimate and tied a simple no-preview rule on an unseen continuation. The
critic's analytic projection is useful structure; the raw-action-only ablation
was weak. The learned B policy operates at the waypoint level, with a fixed
low-level servo. See the [history](docs/experiment_history.md) for details.

## Install and run

Python 3.10+ is recommended. The evaluation runs on CPU; no GPU or robotics
framework is needed.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-train.txt
python -m unittest discover -s tests -v
python summarize_reports.py
```

To run a small fresh evaluation with the included checkpoints:

```bash
python evaluate_online_final_chunk.py \
  --layout-start 1321 --layout-count 1 --candidates 8 --b-trials 1 \
  --chunk-critic-checkpoint data/models/final_chunk_structured_critic.pt \
  --output outputs/smoke.json --plot outputs/smoke.png
```

To reproduce the full two final-chunk comparisons, use the same command with
`--layout-count 120 --b-trials 4`. For the terminal-state scorer, set
`--layout-start 1201` and omit `--chunk-critic-checkpoint`. The full runs are
CPU intensive; the committed JSON files contain their per-layout outcomes
and summaries. Saved report paths to the original workspace are provenance
metadata, not required runtime paths.

The `demo/` folder holds the animations and plots cited in the reports. The
`docs/build_share_brief.py` script rebuilds the one-page PDF and JPG from the
included images; it requires Matplotlib and Pillow.

## Repo contents

```text
docs/             Quick summary, experiment history, PDF/JPG brief
demo/             Selected plots and matched animations
data/models/      Four frozen checkpoints and six key JSON reports
tests/            Focused environment and selector tests
*.py              Environment, policies, evaluators, and support code
```

This is a research prototype. The original large demonstration datasets,
intermediate model variants, exploratory audits, and generated scratch files
are intentionally outside this copy. The included checkpoints reproduce the
reported final-chunk comparisons; this repo does not include the raw data
needed to retrain those checkpoints from scratch.
