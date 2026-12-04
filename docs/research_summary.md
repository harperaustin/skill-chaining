# What we found: downstream-aware steering of a diffusion skill

We built a simplified 2D skill chain with two frozen learned policies. Diffusion **Skill A** carries a long red box to a locally valid parking bay. The box's final orientation controls a moving conveyor obstacle. Waypoint-diffusion **Skill B** must then retrieve and deliver two objects without colliding with that moving box. A can succeed at parking while leaving B with a poor route. The simulation executes actual robot, box, grasp, release, and collision transitions; B begins from A's resulting state. B is learned at the waypoint and gripper-intent level and uses a fixed low-level movement servo. [Environment and policy details](../README.md#task-and-skills)

### Matched task executions

These animations use the same layout, shared A prefix, and B trial seed. **Skill A succeeds in both**. The learned scorer chooses a final A chunk that lets B finish both deliveries; the conveyor-clearance rule chooses a different locally successful chunk after which B fails during the second retrieval.

**Downstream-aware choice: full chain succeeds.**

![Animation of successful Skill A followed by successful learned Skill B](../demo/online_final_chunk_layout1209_b1_scorer_success.gif)

**Geometric-rule choice: Skill A succeeds, then Skill B fails.**

![Animation of successful Skill A followed by failed learned Skill B](../demo/online_final_chunk_layout1209_b1_projected_conveyor_clearance_failure.gif)

**The key finding is that A's final-chunk choice matters for B, even when A succeeds either way.** After a shared 32-action A prefix, learned-B success varied among proposed final eight-action chunks on **117 of 120** layouts in a headroom set. We then compared eight sampled chunks per layout with paired B trials on a separate set of new layouts:

| What “steering” means | Fresh-layout chain success | What the selector used |
| --- | ---: | --- |
| Unsteered | **57.9%** | First proposed final A chunk |
| Geometric rule | **63.8%** | Simulated candidate A terminal state, then projected conveyor clearance |
| Learned downstream scorer | **71.7%** | Simulated candidate A terminal state, then predicted B success; **no candidate B rollout** |

These are results from the same **120 layouts**. The learned scorer gained **7.9 percentage points** over the geometric rule (95% layout-bootstrap interval **+3.3 to +12.3**). Both selected locally successful A chunks on **97.5%** of layouts, so their chain-success difference reflects what happened to B. The controller executed only its chosen chunk in the actual environment. [Online steering report](../data/models/online_final_chunk_confirm1201_1320.json) · [Plot](../demo/online_final_chunk_confirm1201_1320.png)

![Chain success for online final-chunk steering on 120 fresh layouts](../demo/online_final_chunk_confirm1201_1320.png)

*Online final-chunk steering: the learned terminal-state scorer improves chain success over unsteered and geometric selection.*

We then removed the candidate A simulator transition **from the critic's choice**. A learned critic scored each proposed final chunk using the current state, proposed actions, and an analytic estimate of its box destination, heading, and route geometry. On a **separate 120 layouts**, this reached **73.3%**, compared with **62.3%** unsteered and **68.8%** for the conveyor rule. Its paired gain over the rule was **+4.6 points** (95% interval **+0.4 to +8.8**). The critic was statistically indistinguishable from the simulator-preview terminal scorer on that split. This is a useful **analytic-preview chunk critic**, not proof that raw action numbers alone suffice: a raw-action-only ablation performed poorly. [Chunk-critic report](../data/models/online_chunk_critic_confirm1321_1440.json) · [Plot](../demo/online_chunk_critic_confirm1321_1440.png)

![Chain success when the final A chunk is scored before candidate simulation](../demo/online_chunk_critic_confirm1321_1440.png)

*Analytic-preview chunk critic on a second set of 120 layouts.*

**The boundary of the result is important.** When we moved steering earlier, to action 24 with 16 A actions still to run, the critic reached **66.3%** versus **59.2%** unsteered on 60 untouched layouts. The paired interval crossed zero, and it did not reliably beat a simple no-preview conveyor rule. Future A sampling reversed the box's eventual conveyor direction for **47.5%** of repeated continuations of the same proposed chunk. We therefore have evidence for downstream-aware selection of A's **final** chunk in this environment, while robust **mid-skill** steering remains open. [Early-chunk report](../data/models/action24_final1821_1880.json) · [Detailed experiment history](experiment_history.md)

![Held-out continuation success for action-24 chunk selection](../demo/action24_final1821_1880.png)

*Action-24 selection on the continuation unseen by preview selectors: the learned critic ties the no-preview conveyor rule.*
