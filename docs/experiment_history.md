# Skill chaining with downstream-aware steering: experiment history

## Research question and scope

Our question is whether a robot can choose a successful execution of Skill A that leaves the world favorable for Skill B. Local success of A is insufficient: multiple valid A terminal states can lead to different B outcomes. We built a seeded, kinematic 2D environment, trained stochastic diffusion policies, and compared ways to select among A's sampled actions. This is a proof of concept in a simulator, not a robotics benchmark or a physical-robot result.

The experiments use several meanings of **steering**. They should not be combined into one claim:

| Selection method | What is chosen? | Information available when choosing | Interpretation |
| --- | --- | --- | --- |
| Full-rollout oracle | One complete A rollout | Simulated A and B outcome for every candidate | Diagnostic headroom; expensive and privileged |
| B-probe oracle | One candidate A outcome or chunk | Several simulated B trials per candidate, with separate trials for evaluation | Finite-sample headroom; still expensive |
| Terminal-state scorer | One A candidate after simulated A execution | A's resulting state and fixed task geometry; no test-candidate B outcome | Learned downstream prediction, but candidate A simulation is required |
| Final-chunk analytic critic | One proposed final eight-action A chunk | Current A state, proposed actions, and analytic projected geometry; no candidate simulator transition or B rollout for its choice | Online chunk selection in this simplified kinematic task |
| Action-24 critic | One proposed eight-action chunk while 16 A actions remain | Current state, proposed chunk, and immediate post-chunk analytic geometry; no future A or B rollout for its choice | Earlier-boundary steering test; result remains uncertain |

In every learned-scorer experiment, the A and B policies are frozen during candidate selection. Evaluation runs the selected actions through actual environment transitions. Reported intervals resample **layouts**, rather than treating multiple B trials on one layout as independent layouts. Rates from different task variants or layout ranges are not directly comparable.

## 1. Establishing a working chain and stochastic A

We first implemented a shared 2D state with robot, box, target, workspace limits, grasp/release actions, and collision checks. Scripted A moved a grasped red box through incremental actions; scripted B attempted to reach the purple target. This verified both outcomes required by the research question: A can succeed while B fails, and both can succeed. Seeded resets and trajectory plots/GIFs made these cases reproducible. See the original [failure](../demo/demo_failure_seed0.gif) and [success](../demo/demo_success_seed0.gif) demonstrations.

Demonstrations were recorded as state/action/next-state transitions and split by layout seed. A first PyTorch DDPM that tried to learn *all* of A—approach, grasp, carry, release, and return—completed only **2/100** validation A rollouts. We therefore made the learned option explicit and narrower: a fixed scripted setup grasps the box, a diffusion policy controls all 40 carried-box movement actions, and a fixed handoff releases the box and returns the robot to B's start. The resulting transport policy reached **96/100** A success and **77/100** chain success on validation, and **98/100** A success and **83/100** chain success on held-out test. Across ten stochastic A samples per layout, both B outcomes occurred on **8/10** test layouts. These results established a usable frozen stochastic A with outcome diversity.

An initial oracle sampled up to 32 *complete* A rollouts from the same start. On 50 small held-out test pools, the oracle reached **100%** chain success by four candidates versus **86%** for the unsteered first sample. A learned terminal-state classifier also reached **100%** at four candidates, but a simple straight-route clearance rule did equally well. This verified the selection pipeline and showed why the original straight-line B was too easy to support a distinctive learned-steering claim.

## 2. Making B learned and harder, and rejecting easy explanations

We added wall detours, pickup and delivery, grasp/release checks, carried-object collisions, and later two sequential retrievals. An early raw movement-action diffusion B performed poorly; a waypoint-output diffusion B with a fixed-speed, collision-checked servo was more competent. A release-label audit found that many timeouts occurred after the carried target had reached the drop-off but the model never requested release. Labeling release intent in the approach region corrected that training issue. The corrected learned B reached **151/165 (91.5%)** success after A on one held-out test, but the task then had too little room for downstream selection. The B used in our final conveyor results is a separately trained **waypoint diffusion** policy, not a fully learned low-level movement-action policy.

Several task revisions were useful negative controls. They are separate experiments, not replications of the final conveyor result:

| Variant | What A changed for B | Finding |
| --- | --- | --- |
| Wall-detour retrieval | Outbound and return routes | A learned scorer matched a hand-coded route-clearance rule; the old straight-line rule ceased to explain B, but route geometry still did. |
| Service bay | Whether A's box blocked the delivery work area | A first-clear-pad rule reached **76.7%** versus **66.7%** for the learned scorer on 30 new layouts. The dominant effect was an explicit geometric exclusion. |
| Mobile dock | B's delivery goal moved with A's parked box | The learned scorer reached **83.75%** versus **81.25%** for an x-only predictor on 40 new layouts; the paired selection difference was uncertain. It predicted probabilities better, but did not establish superior chain selection. |
| Fixed-goal manipulation | Box placement affected object pickup, orientation, and delivery routes | A four-probe B oracle did not beat the strongest simple geometry rule on 30 new layouts. Learned-B execution failures also limited the result. |

These failed comparisons changed the design criterion: B had to be competent, A had to yield different *useful* outcomes from a shared state, and a learned selector had to beat strong rules on new layouts. A high hindsight maximum alone was not enough because it selects using evaluation outcomes.

## 3. The conveyor task that created useful downstream variation

The final task has a long red box and two long purple objects. Frozen diffusion A carries the box into one of eight locally valid parking bays. **A succeeds** when it releases the box in a valid bay after the transport option and handoff. The box's final **heading** chooses the direction of a vertical conveyor. During B, the box moves on every action and can obstruct the robot or a carried object. Learned waypoint-diffusion B must retrieve and deliver both purple objects, with a 400-action budget per retrieval; **B succeeds** only if both deliveries finish. The two targets and docks are fixed before A begins. A's actual state, including box pose and induced velocity, becomes B's initial state.

The B checkpoint for this variant was trained from **2,413** successful scripted B demonstrations. It predicts local waypoints and gripper intent; a small servo applies movements and collision checks. It remains learned at the route/waypoint level, with a scripted low-level movement primitive.

Two tests established headroom before fitting a deployable scorer:

1. After a common **16-action A prefix**, eight alternative A continuations produced different chain outcomes. On 120 new layouts, a four-probe learned-B selector reached **76.9%** chain success versus **62.9%** for the first locally successful A continuation and **68.8%** for the strongest state-only rule. The gain over that rule was **8.1 percentage points**, with a layout-bootstrap 95% interval of **+2.7 to +13.5**. This was continuation-selection headroom using B simulations, not online no-rollout steering.
2. After a common **32-action A prefix**, eight proposed final chunks were sampled from the same observed state. On 120 fresh layouts, **95.6%** of A branches succeeded. Learned-B success rates differed among final chunks on **117/120** layouts, and both conveyor directions occurred on **108/120**. This matters because sampling more actions can help only when A's successful outcomes vary in ways relevant to B. [Final-chunk pool and audit](../data/models/conveyor_orientation_next_chunk32_scorer_headroom_confirm1080_1199.json)

## 4. Learned downstream scoring and actual final-chunk execution

We trained a small terminal-state MLP to predict B success from completed A box/robot state, conveyor velocity, fixed task geometry, and route-clearance features. It did not see test-candidate B outcomes. In a held-out final-chunk selection audit, it reached **72.7%** chain success versus **66.7%** for the strongest state-only rule and **66.3%** for projected conveyor clearance. Its gain over the strongest rule was **+6.0 points** (95% layout-bootstrap interval **+0.4 to +12.1**). This was a promising downstream predictor, but the candidate chunks had been simulated to obtain their terminal states. [Scorer audit](../data/models/conveyor_terminal_scorer_headroom_confirm1080_1199.json)

![Held-out terminal-state scorer audit](../demo/conveyor_terminal_scorer_confirm1080_1199.png)

*Terminal-state scorer audit: A candidates were simulated to obtain terminal states; B evaluation trials were held out from selection.*

We then integrated that scorer into a live final-chunk controller. The controller executed A's first 32 actions once, sampled eight proposed final chunks, simulated each candidate A chunk in a disposable copy, scored its terminal state **without a B rollout**, and executed **only the chosen chunk** in the actual state before running learned B. On **120 new layouts (1201–1320)**, chain success was **71.7%** for the learned scorer, **57.9%** unsteered, and **63.8%** for projected conveyor clearance. The paired gain over that geometric rule was **+7.9 points** (95% interval **+3.3 to +12.3**). Both the scorer and the rule achieved **97.5% A success**, so their chain difference came from B's downstream outcome rather than more frequent local A success. This is our clearest positive online result. [Full report](../data/models/online_final_chunk_confirm1201_1320.json) · [Plot](../demo/online_final_chunk_confirm1201_1320.png) · [Matched success](../demo/online_final_chunk_layout1209_b1_scorer_success.gif) / [failure](../demo/online_final_chunk_layout1209_b1_projected_conveyor_clearance_failure.gif)

![Online final-chunk chain success with terminal-state scoring](../demo/online_final_chunk_confirm1201_1320.png)

*Live final-chunk selection on 120 new layouts. The controller executes only the chosen chunk in the actual state.*

## 5. Scoring a proposed final chunk before candidate simulation

The next model scored the **current A state plus a proposed final eight-action chunk** before any candidate `Environment.step` call. Its features also used a cheap analytic projection: sum the proposed movement deltas to estimate the box destination, infer heading from the last movement, infer conveyor direction, and compute route features. This avoids candidate A simulation and B rollout *for the critic's choice*. It is a model-based analytic preview, **not** a model-free raw-action value function. The evaluator still simulated candidates for the other comparison methods, but computed the critic's choice first. [Implementation](../chunk_critic.py)

The raw state/action-only ablation reached **55.0%** on development layouts; adding analytic kinematic and route features raised it to **65.8%**. On a separate **120-layout** live comparison (1321–1440), the structured chunk critic reached **73.3%** chain success, versus **62.3%** unsteered, **68.8%** for the conveyor rule, and **72.5%** for the simulator-preview terminal scorer. Its paired gain over the conveyor rule was **+4.6 points** (95% interval **+0.4 to +8.8**). Its **+0.8-point** difference from the terminal scorer was uncertain. A success was **97.5%** for the critic versus **98.3%** for the geometric rule. This demonstrates a useful final-chunk selection without a candidate simulator transition at choice time in the simplified kinematic setting. [Full report](../data/models/online_chunk_critic_confirm1321_1440.json) · [Plot](../demo/online_chunk_critic_confirm1321_1440.png) · [Matched success](../demo/online_final_chunk_layout1321_b0_chunk_critic_success.gif) / [failure](../demo/online_final_chunk_layout1321_b0_projected_conveyor_clearance_failure.gif)

![Final-chunk analytic-preview critic comparison](../demo/online_chunk_critic_confirm1321_1440.png)

*The proposed final chunk is scored before candidate simulation using analytic projected geometry.*

## 6. The harder test: steering at action 24

At A action 24, we sampled eight candidate chunks while **16 A actions remained**. Each candidate was executed through actual transitions, then followed by two independently seeded frozen-A continuations; learned B ran twice from each resulting state. The critic's label was mean chain success over those four outcomes. At selection time, it saw the current state, proposed eight actions, and analytic geometry immediately after that chunk. It did **not** see the two future A chunks, terminal A states, or B outcomes. Candidate A continuation noise was independently seeded by branch; B trial seeds were shared.

An 80-layout structured critic outperformed the raw-action version on the first development set. We also tested pairwise ranking and regularized within-layout linear models; neither improved the development selection result. After an exploratory 60-layout test gave a weak gain, we collected 160 more training layouts. The larger-data structured model reduced probability-prediction error on combined development layouts (Brier **0.0753 → 0.0729**) but lowered chunk-selection success (**59.1% → 57.2%**). We froze the original model before examining 60 new final layouts (1821–1880).

On that final range, the early critic reached **66.3%** chain success averaged over both continuations and B trials, versus **59.2%** unsteered and **63.8%** for a no-preview post-chunk conveyor rule. Its gains were **+7.1 points** versus unsteered (95% interval **−1.3 to +15.4**) and **+2.5 points** versus the rule (**−5.8 to +10.8**). Both intervals include zero. On the second A continuation, unseen by the simulator-preview comparators, the critic and no-preview conveyor rule tied at **70.0%**. The critic selected slightly fewer A-successful continuations than unsteered (**95.8%** versus **97.5%**), while B success conditional on A rose from **60.7%** to **69.1%** in the point estimates. This pattern is suggestive but not a confirmed steering gain. [Full report](../data/models/action24_final1821_1880.json) · [Held-out-continuation plot](../demo/action24_final1821_1880.png) · [Matched success](../demo/action24_layout1821_continuation0_b0_early_chunk_critic.gif) / [failure](../demo/action24_layout1821_continuation0_b0_unsteered.gif)

![Action-24 results on held-out A continuations](../demo/action24_final1821_1880.png)

*Earlier-boundary selection remains uncertain: the critic ties the no-preview conveyor rule on the continuation unseen by preview methods.*

The early critic's Brier score (**0.077**) beat a constant-rate predictor (**0.101**), yet its **within-layout score/outcome correlation was only 0.041**. Thus it learned overall layout difficulty better than the ordering among proposed chunks. The same candidate chunk produced opposite conveyor directions across its two future A continuations **47.5%** of the time. This makes earlier selection substantially less predictable than final-chunk selection. A late-boundary reference on these layouts reached **70.4%** with the frozen final-chunk critic, **72.1%** with the terminal scorer, and **75.0%** with the conveyor rule, but it used a different A decision point and B seed schedule, so it is not a paired early-versus-late effect estimate. [Late-boundary report](../data/models/late_final_chunk_critic_test1821_1880.json)

## What the evidence establishes

**Supported:** In this 2D conveyor task, successful executions of the same frozen diffusion A can leave meaningfully different conditions for a competent learned waypoint B. Selecting A's *final* chunk for predicted downstream B success improved full-chain completion over unsteered and strong geometric selection on disjoint 120-layout tests. One version used simulated candidate A terminal states; another scored proposed final chunks with analytic projected geometry before candidate simulation.

**Not established:** Reliable steering earlier in A, superiority of a raw-action-only value model, a fully learned low-level B policy, performance in richer physical robotics, or a general advantage over geometry across task families. The action-24 point estimate was positive but uncertain and tied a simple rule on held-out continuations. Earlier easy-task and high-ceiling results are useful engineering steps, not independent evidence of the final claim.

For code, commands, and included checkpoints, see the [README](../README.md). This document records the state of the experiments through the action-24 audit; it does not imply a new training run or new result.
