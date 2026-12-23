# Research Log 2 - VLA Memory on SmolVLA

## Executive summary (state at 2 Dec 26)

**Problem.** Learn new tasks one after another without forgetting earlier ones: frozen backbone, no task identity at inference, no replay, no per-task parameters.

**Method.** Sparse product-key memory modules sit beside selected MLPs (MLP(x) + Memory(x)) in the action expert and the VLM language model. Each slot value is a rank-2 LoRA transform of the hidden state; sequential adaptation updates only slot values. Three mechanisms keep tasks apart:
- **Geometry before content.** The backbone is fine-tuned on the pretraining suite (libero_90) without memory. A router warm-up then trains only keys and query projections (values pinned at zero) on routing losses: inter-task separation on the joint slot distribution, a small contrastive term, an expert router anchored to the pooled instruction hidden state, and a pooled VLM key for the state region. The routers then freeze and an A-phase fills the values on libero_90.
- **Stationary addressing.** Routing reads memory-free backbone features (a frozen pre-pass), so writing values never moves where a task reads.
- **Protected writes.** Each step writes only the top-t slots by TF-IDF score (t = 3072 per site); earlier tasks' core slots score zero (protection β = 4, rank mode, corefrac).

**Paper cell** (pi05: PaliGemma-2B VLM + 300M action expert). Expert sites [4,6,8,10,14,16], VLM sites [5,7,9,11,13,15]; adjacent pairs share a table except the two deepest expert sites: 12 sites, 7 tables of 65,536 slots, ~2.7B value parameters. Sequential: 5,000 steps per task, value LR 2e-3 → 2e-4. Instrument: 25 episodes × 4 paired seeds per task, a retention triangle and a paired-noise loss matrix.

**pi05 headline results** (ten libero_10 tasks in sequence, 4-seed means; drift = own-task loss from just-trained to final):

| Row | Success | Drift |
|---|---|---|
| Full fine-tune on all ten tasks jointly, from the libero_90 base (ceiling) | 79.7 | — |
| Multitask LoRA r512 (one adapter, all tasks jointly) | 77.1 | — |
| Per-task LoRA specialists, task identity given (r512 / r128 / r64 / r32) | 74.9 / 69.5 / 68.8 / 63.7 | — |
| **Ours, sequential** | **65.1** | **+28.5%** |
| Naive sequential LoRA r512 / parameter-matched r1216 | 9.7 / 8.6 | +740 to +1567% (r256, 5 tasks) |
| RETAIN (weight merging, α 0.5) | 8.2 | +477% |
| Naive sequential full fine-tune | 7.7 | — |
| O-LoRA r64 | 6.5 | +72% (stops learning after task 2) |

- **Retention.** Earlier tasks average 62.2 after all ten blocks (naive: 0.0); tasks 1–5 score 64.6, tasks 6–10 65.6.
- **Order and length.** Reversed order: 62.4, inside the ±3-point replicate band. Five tasks: 65.2, drift +3.9%.
- **Ablations** (five tasks, control 66.0):
  - No stationary addressing: 64.4, but retention change Δ_final −4.0 against the control's +0.4, all on the oldest task.
  - No protection: 59.8, oldest task 32 against 53.
  - Routers and values trained jointly at matched LR: 59.0, lost acquiring the newest task (37 against 51).
  - No separation loss: fails the background-overlap gate at all six expert sites. No contrastive loss: little change.
- **Real robot** (WidowX AI, five tasks, function space only): drift +2.7% against +2356% for naive LoRA, and lower own-task loss than every r64 specialist. No robot rollouts exist.
- **Limits.** The basket family (envs 7, 0, 1: one scene, near-identical tasks) accounts for the whole deficit against the specialists; env 7 is the worst drift cell. Overall the method matches roughly an r45 specialist and sits 14.6 below the joint fine-tune.

**SmolVLA reproduction** (Entries 1–4). The same staged recipe and instrument on SmolVLA (~450M parameters), from an all-weights libero_90 base.
- Layout: 11 sites, 7 tables, ~1.5B value parameters. Warm-up at separation 2, the only separation weight that keeps every expert site above the core50 floor; otherwise pi05's cell settings.
- Chunks execute 10 actions (pi05: 50), so absolute numbers do not compare with pi05.
- LoRA rows adapt attention and MLP in both towers with α = r. LR is 1e-3, except where 1e-3 was unstable: r256 specialists and naive sequential at 3e-4, multitask at 1e-4.

| Row (ten libero_10 tasks, 4-seed means) | Success |
|---|---|
| Per-task LoRA specialists, task identity given (r32 / r64 / r128 / r256) | 85.9 / 85.8 / 84.5 / 84.1 |
| **Ours, sequential** | **81.7** |
| Full fine-tune on all ten tasks jointly | 79.6 |
| Multitask LoRA r128 (one adapter, all tasks jointly) | 72.2 |
| Zero-shot (libero_90 base) | 7.2 |

- **Retention.** Each task scores 86.5 on average just after training, matching the specialists. After all ten blocks the earlier tasks average 79.8, 5.3 below their just-trained level. The loss is uneven (e4 −20, e7 −16, the rest within ±7) and does not grow from five tasks (−5.0) to ten.
- **Naive sequential LoRA r128** (five tasks): every earlier task is at 0 from block 2; final row 10.6, against 81.0 for the memory's five-task run.
- **Against pi05's shape.** As on pi05, sequential memory sits far above naive training and close to the specialists. Unlike pi05, the specialists do not rise with rank, and the two joint-training rows sit below both the specialists and the memory (on pi05 they were the top two rows).
- **Replicate.** The ten-task run repeats the five-task run's first five blocks to within ~3 points per cell.

**Twenty new tasks** (Entries 5–6). The same SmolVLA setup on the first 20 of the 60 libero_ext tasks in a random order (`cell_s2_ext20v6_rand1`; 25 episodes × 4 paired seeds).
- **Acquisition matches the specialists.** Just-trained success averages 67.0 (per-task LoRA r128 specialists: 66.9) and does not fall with the number of tasks, with 30–39% of each table protected while task 20 trains.
- **Retention does not hold.** The earlier tasks fall from 65.4 just after training to 38.3 after all 20 (libero_10, ten tasks: −5). The sharpest drops come from related tasks (same fixture, different target).
- **The loss matrix under-reports it.** Task 3's success fell 72 → 10 when task 11 trained, while its loss rose only from 0.112 to 0.119. Mean loss drift +41.7%.
- **Two write-protection changes, applied to tasks 16–20 only** (Entry 6). Change in the first 15 tasks over those five:

  | | Original | Hard veto at u = 1 (leak closed) | Hard veto at u ≥ 0.25 |
  |---|---|---|---|
  | Tasks 1–15, row 15 → row 20 | −14.2 | −16.5 | −12.6 |
  | Row 20, mean over tasks 1–19 | 38.3 | 38.8 | 40.1 |
  | New tasks' just-trained loss | 0.089 | 0.092 | 0.121 |
  | Table vetoed while task 20 trains | — | 35% | 76% |

  Closing the leak costs the new tasks little and does not reduce forgetting. The wider veto changes retention within seed noise and raises the new tasks' loss by 36%. Each arm is one training run.

The SmolVLA prototype (E0–E17) used the earlier joint protocol on four tasks (best 57.5%, not comparable). History: `research_log.md`, summarised in `summary_research_log.md`.

**Plan: Paper 1, capacity, growth and priors for sparse memory** (the thesis plan, `phd_deliverables/upgrade_viva/conversion/chapters/05_future_work.tex`). Five items. Items 1 → 2 → 3 run in sequence, each building on the one before; items 4 and 5 are parallel threads.

1. **Scale the task sequence to 30–60 tasks.** The tasks are new environments built in the LIBERO simulator, with demonstrations generated for them. They are not drawn from libero_90 (the thesis plan's source), which is the pretraining corpus.
   - Protocol as now, in at least two task orders: related tasks grouped, and interleaved.
   - Retention matrix in full at every fifth task, the diagonal at every task.
   - Deliverable: acquisition, retention and loss increase as functions of the number of tasks K, with the protected-slot statistics at each boundary.
   - Why this range: on pi05 each task's core is ~1.7% of an expert table, and unrelated cores overlap at ~0.024 per pair, close to random placement. The share of a new task's reads outside every earlier core then falls as ~(1 − 0.024)^(K−1): 0.80 at K = 10 (measured 0.72–0.86), 0.30 at K = 50. The point where the write rule stops finding enough unprotected slots has never been measured.
2. **Measure capacity and calibrate a saturation detector,** on item 1's runs. Set marginal plasticity (task K's success at a fixed adaptation budget, against K) against the protection statistics: the protected fraction, and ω_K, the share of a new task's read mass outside every earlier core. Both statistics come from a forward pass before any values are updated. The detector is the ω_K (or protected fraction) at which plasticity starts to fall.
3. **Add capacity on detected saturation.** Grow only when the detector fires, and never change an existing lookup (stationary addressing). Candidates:
   - a writable value stacked on a contended slot (equivalent to widening the slot);
   - reserved tables, warmed up but held at zero values with gates closed, opened when the detector fires;
   - a floor on the protection score, so stale cores can be revised (consolidation; no new parameters).

   Compared on item 1's saturated sequences: acquisition of tasks after the trigger, retention of tasks before it.
4. **Meta-learned prior over memory contents.** Replace multitask value fill with first-order meta-learning (Reptile or first-order MAML) of the values' initialisation and the components every task shares (gates, output projections, shared tables). Deliverable: demonstrations or adaptation steps to reach a target success on a held-out task, for zero initialisation, multitask fill and the meta-learned prior.
5. **Selective engagement.** The memory is always in the loop, and the pretraining tasks have never been evaluated after sequential adaptation.
   - First step: libero_90 success before and after the ten-task sequence. Both SmolVLA checkpoints exist (the libero_90 base and the ten-task run's final).
   - If retention there is acceptable, the rest is a refinement. If not, add a per-input bypass to the memory-free pre-pass prediction, decided by one of: retrieval confidence, the existing gate trained to close on pretraining inputs, a null slot the routers learn to send pretraining inputs to, or the spread of sampled action chunks.

---
## Entry 1 - 6 Nov 26 (SmolVLA reproduction of the paper recipe, and the baselines it needs)

**Why SmolVLA.** Compute is now a shared cluster. SmolVLA (~450M parameters) costs about a tenth of pi05 per step, which buys iteration and training-seed replicates (pi05 had one replicate pair, hence the ±3 band). The aim is to reproduce the *shape* of the pi05 result under the same protocol (libero_90 → libero_10, same task order, same instrument): sequential memory at least matching the per-task specialists, far above naive sequential training, with small drift. Absolute numbers are not expected to transfer, so comparisons stay within SmolVLA.

**Base (stage 1).** All weights end to end, mirroring pi05's stage 1: smolvla_base on libero_90, no memory, 50k steps at batch 32, warmup 4k, cosine decay over 50k.
- Optimizer: SmolVLA's default (AdamW 1e-4 → 2.5e-6), as pi05 used its own (2.5e-5). With bf16 weights most 2.5e-5 updates would fall below bf16 resolution.
- Dtypes as HF's SmolVLA recipe (bf16 VLM and expert, no autocast). Two cameras, HF's LIBERO convention (pi05 filled a third slot with an empty image).
- All weights because the memory routes on and adapts VLM features, which on pi05 were LIBERO-adapted; the libero_90 substrate was worth +10.6 even to a full fine-tune (E60 add-9).

Both datasets were rebuilt from public sources and checked against the simulator by open-loop replay.

**Evaluation.** Same instrument (25 episodes × 4 paired seeds, retention triangle, paired-noise loss matrix), executing 10 actions per predicted chunk (`n_action_steps=10`). The SmolVLA paper's LIBERO ablation (its Table 13) gives 80.3 / 82.8 / 70.8 / 51.8 for 1 / 10 / 30 / 50 actions per chunk: 50 would push every row toward the floor, and replanning every step buys nothing over 10. The pi05 rows used 50 (pi05's default), one more reason the absolute numbers do not compare.

**Baselines.** From the SmolVLA libero_90 base, same instrument: zero-shot floor (pi05: 10.6); joint all-weights fine-tune on all ten tasks (ceiling); ten per-task LoRA specialists; multitask LoRA (one adapter, all ten tasks, 50k steps); naive sequential LoRA. They set the bars, the per-task difficulty and the seed noise that later arms are scored against.

Open: LoRA targets and rank. HF's default SmolVLA LoRA adapts only the expert's q/v and the action/state projections; the pi05 rows adapted attention and MLP in both towers. pi05's rank rule (smallest power of two above the per-site bottleneck, 2 × heads × knn = 288) gives r512, close to full rank on SmolVLA's 720- and 960-wide matrices.

**Memory port.** Every memory option carries over. Differences that matter:
- SmolVLA's VLM is SmolVLM2 cut to 16 layers (width 960), with a 16-layer expert (width 720); attention alternates between joint self-attention and expert-to-VLM cross-attention.
- The robot state is one continuous token in the prefix (pi05: dozens of state-as-text tokens), so the VLM memory covers the instruction tokens plus one state token.
- Nothing reads the last VLM layer's output, so it can carry no memory.

First layout, pending the probes below: expert [4,6,8,10,12,14] with (4,6) and (8,10) shared; VLM [5,7,9,11,13] with (5,7) and (9,11) shared. pi05's relative depths without the dead layer: 11 sites, 7 tables.

**What might not transfer.**
1. With one state token the VLM sites see far fewer distinct reads per batch. That risks write-mask saturation (E65 add-14: protection is bypassed once top-t reaches the read-set size) and leaves less VLM capacity per sample, where on pi05 the VLM side was the largest fit lever (E44).
2. Routing-loss weights, gate bands, top-t, value LR and bank size were calibrated on pi05; the real-robot port needed four warm-up arms (E65).
3. Seven tables are ~1.5B value parameters on a 450M model (pi05: ~0.7× the model), which sharpens the "added parameters" objection; bank size may need revisiting.

**Order.**
1. Base, zero-shot floor and baselines.
2. Alongside: an E44-style compass (LoRA on the expert, the VLM or both, on e4, e9, e7) and a per-layer geometry probe of the frozen base, to choose the layout.
3. The paper cell: warm-up and held-out audit, then A-phase and five tasks, with triangle and loss matrix.
4. Recalibrate whatever fails, one change per arm, cheapest instrument first.
5. Confirm on ten tasks, in reversed order, with replicate training seeds.

---
## Entry 2 - 7 Nov 26 (router warm-up sweeps on the SmolVLA libero_90 base: separation and expert anchor)

**Why.** The warm-up's geometry depends on how crowded the frozen backbone's features are, which changes with the backbone. On pi05 two knobs decided it:
- **Separation.** Removing it failed the background-overlap gate at all six expert sites (E68 C1).
- **Expert anchor weight.** Narrow window: 0.5 over-compacted, 0.35 failed, 0.40 passed (E53–E54). It mixes the normalised pooled instruction hidden state with the token's own normalised features, so its best value depends on how crowded the expert features are relative to the instruction features.

Contrastive was not swept: E68 C2 found it redundant with pooled VLM routing (revisited in Entry 3).

**Design.**
- Start: the SmolVLA libero_90 base (Entry 1).
- Reduced layout: three solo sites per tower, expert [4, 8, 14] and VLM [5, 9, 13], no sharing. With frozen-base routing each site's router trains on its own losses from memory-free features, so per-site certificates should carry over to fuller layouts.
- Warm-up as the paper cell (10k steps, batch 32, router LR 1e-4, values pinned at zero, contrastive 0.05, VLM pool (1, 0.5), pre-pass). Audit as pi05's (all ten libero_10 tasks, 400 steps × batch 8, value LR 1e-12).
- Arms: a reference at separation 8 and anchor 0.4 (the paper values), plus single changes: separation 2 and 32, anchor 0.2 and 0.6.
- Reads per site: famIoU, bgIoU, core50, min-task effnum. pi05's bands (expert bgIoU ≤ 0.10, mean core50 ≥ 400, min effnum ≥ 300; VLM min effnum ≥ 150) are a guide, not a gate.

**Pre-registered reads.**
- Separation: overlap falls as separation rises, with capacity the likely price at 32. Take the lowest overlap that keeps capacity above the floors.
- Anchor (expert sites only): pi05 showed a U in famIoU, with capacity falling as the anchor rises. Where the U's bottom sits says how crowded SmolVLA's expert features are relative to its instruction features.
- Plan: reference passes → the best value on each axis goes to the full layout; capacity short in every arm → next sweep follows the real robot (contrastive up, separation down); overlap high in every arm → separation higher.

**Correction (11 Nov 26): the VLM half of this sweep is void.** Two bugs on the SmolVLA span path:
- Truncated span: every sample was cut to the batch's shortest valid span. The state token ends each span, so the losses saw ~47% of span positions and the state token in ~6% of samples, mostly the instructions' shared leading words.
- Wiped queue: the routing queue was re-created empty whenever the batch's longest span changed, several times per 30 steps.

The VLM routers were trained on almost no task signal. The expert sites were unaffected (no token mask, fixed 50 rows per sample). Fixed in 5f59e3ef; the separation arms were rerun (addendum).

**Results** (8 Nov 26). Each cell: famIoU / bgIoU / mean core50 / min-task effnum, held-out audit on all ten libero_10 tasks. Expert sites:

| Arm | E4 | E8 | E14 |
|---|---|---|---|
| separation 2 | 0.106 / 0.026 / 554 / 563 | 0.094 / 0.025 / 524 / 685 | 0.138 / 0.055 / 1130 / 895 |
| **reference** (separation 8, anchor 0.4) | 0.088 / 0.018 / 400 / 423 | 0.075 / 0.018 / 393 / 529 | 0.122 / 0.041 / 817 / 787 |
| separation 32 | 0.076 / 0.012 / 299 / 332 | 0.069 / 0.012 / 299 / 407 | 0.105 / 0.029 / 579 / 716 |
| anchor 0.2 | 0.155 / 0.058 / 1246 / 805 | 0.106 / 0.042 / 886 / 868 | 0.145 / 0.073 / 1538 / 1027 |
| anchor 0.6 | 0.071 / 0.005 / 136 / 282 | 0.067 / 0.007 / 171 / 272 | 0.105 / 0.023 / 453 / 684 |

VLM sites: void (see the correction); first-sweep and rerun numbers are in the addendum.

Against the pi05 expert bands:
- Separation 2 and anchor 0.2 pass every clause.
- The reference misses narrowly: E8 mean core50 393 against 400; E4 is exactly 400.
- Separation 32 fails core50 at E4 and E8 (299).
- Anchor 0.6 fails both capacity clauses at E4 and E8 (core50 136 / 171, min effnum 282 / 272).

**Reading.**
- **Capacity, not overlap, is the constraint on SmolVLA.** Every expert site is well inside the overlap band in every arm (worst bgIoU 0.073). The arms differ in whether the cores stay large enough, and the paper settings sit on the capacity floor.
- **Separation behaved as pre-registered.** Overlap falls monotonically with separation (E4 bgIoU 0.026 → 0.018 → 0.012) and the cores shrink with it (E4 core50 554 → 400 → 299).
- **Anchor: no U.** Over 0.2–0.6, overlap, family overlap and core size fall together at every expert site (E4 famIoU 0.155 → 0.088 → 0.071; core50 1246 → 400 → 136). Capacity collapses at 0.6 before any famIoU minimum appears, as 0.5 over-compacted on pi05.
- **Outcome.** Neither fallback applies. Separation 2 (anchor 0.4) and anchor 0.2 (separation 8) pass; both trade overlap for capacity, which SmolVLA can afford. Ranked background-overlap first (the pi05 rule, E56), separation 2 leads (E4/E8/E14 bgIoU 0.026/0.025/0.055 against 0.058/0.042/0.073); ranked on capacity, anchor 0.2 leads (cores 1.6–2.3× larger).

### Entry 2 addendum (12 Nov 26): separation arms rerun with the VLM loss fix

**Expert sites replicate.** The fix does not touch expert routing. famIoU and bgIoU match the first sweep to three decimals, mean core50 to within 1% (reference E14 822 against 817) and min effnum to within 2%. The expert readings stand.

**VLM sites, first sweep (truncated span) and rerun (every valid span row).** famIoU / bgIoU / mean core50 / min-task effnum:

| Separation | V5 | V9 | V13 |
|---|---|---|---|
| 2, first | 0.212 / 0.050 / 777 / 1320 | 0.194 / 0.061 / 1113 / 1815 | 0.215 / 0.091 / 1770 / 2693 |
| 2, rerun | 0.204 / 0.043 / 827 / 843 | 0.189 / 0.053 / 1084 / 1041 | 0.202 / 0.080 / 1832 / 2168 |
| 8, first | 0.213 / 0.049 / 745 / 1263 | 0.191 / 0.060 / 1101 / 1693 | 0.217 / 0.088 / 1720 / 2593 |
| 8, rerun | 0.206 / 0.042 / 781 / 546 | 0.186 / 0.048 / 933 / 606 | 0.200 / 0.070 / 1508 / 1441 |
| 32, first | 0.212 / 0.048 / 733 / 1238 | 0.192 / 0.057 / 1045 / 1366 | 0.216 / 0.085 / 1632 / 2243 |
| 32, rerun | 0.191 / 0.039 / 705 / 452 | 0.188 / 0.042 / 776 / 409 | 0.203 / 0.061 / 1177 / 913 |

**Reading.**
- **The VLM routers now respond to separation.** Overlap and footprint fall together as separation rises, at every site (V13 bgIoU 0.080 → 0.070 → 0.061; min effnum 2168 → 1441 → 913).
- **The fix alone tightens and separates the VLM routing.** At matched separation, min effnum drops 1.5–3× and bgIoU 10–30%. At V5, overlap falls while the mean core grows (reference: bgIoU 0.049 → 0.042, core50 745 → 781). Per-task core ranges widen (reference V5 424–1204 → 209–1559), so footprints now differ by task.
- **Within the sweep, VLM separation slides along one overlap-versus-footprint curve,** as at the expert sites: bgIoU ÷ core50 is roughly constant across weights (V5 5.2, 5.4, 5.5 ×10⁻⁵).
- **Family overlap does not move:** famIoU 0.19–0.21 in every arm, against 0.08–0.145 on pi05's cell. Untested explanation: instruction tokens are routed one at a time and dominate the VLM reads, and the basket tasks' instructions share most of their words.
- **Against pi05's VLM cell:**
  - bgIoU is inside its range at separation 8 and 32 (0.039–0.070 against 0.023–0.074); separation 2's V13 is 0.080.
  - Min effnum is inside at V5/V9 for separation 8 and 32 (409–606 against 250–750) and above at V13; every arm clears the floor of 150.
  - Mean core50 is still broader at V9/V13 (776–1832 against 188–842).

---
## Entry 3 - 12 Nov 26 (separation 2 carried forward; contrastive sweep; first paper-cell chain on SmolVLA; zero-shot floor)

**Decision: separation 2, anchor 0.4.** One separation weight serves both towers.
- Expert: the only separation weight that clears the core50 floor at every site (reference E8: 393 and 394 in the two sweeps; separation 32: 299). Its overlap (bgIoU 0.026 / 0.025 / 0.055) is below pi05's cell at the same depths (0.038 / 0.037 / 0.058) and below anchor 0.2's (0.058 / 0.042 / 0.073).
- VLM: the loosest of the three (min effnum 843–2168; V13 bgIoU 0.080), but all three clear the VLM floor. No per-tower weight unless the VLM side causes trouble.

**Contrastive sweep.** On pi05 the contrastive weight c moved capacity, but its direction flipped between regimes:
- Joint training (E24–E25): c compacted footprints (core50 2,643 / 1,752 / 1,162 at c 0.01 / 0.05 / 0.1; c = 0 sprawled).
- Frozen base (E68 C2): removing c shrank the cores (expert core50 713–2,019 → 432–1,446; VLM min effnum 250–750 → 158–276) and lowered overlap with them.
- Real robot (E65): the arm that cleared capacity raised c from 0.3 to 1.0, together with three other changes.

That is one clean frozen-base measurement. Arms: c = 0, 0.2 and 1.0 at separation 2, warm-up and audit on the reduced layout (`wu2_sep2` is c = 0.05).

**Pre-registered reads.**
- **Primary read: overlap per unit footprint (bgIoU ÷ core50).** On SmolVLA, separation and anchor both move along one curve: the ratio is 4–5 ×10⁻⁵ at every expert site in every arm. Footprints placed at random also overlap in proportion to their size, so these knobs resize footprints without placing them better.
  - Flat across c: c is a third copy of the same dial; keep 0.05 and close the axis.
  - Falling (larger cores without proportionally more overlap, or less overlap without proportionally smaller cores): c moves the curve. Worth a full chain, probably with a higher separation.
- pi05's hint is mixed: in E68 C2, removing c lowered the ratio by 15–36% at the expert sites and raised it by 10–47% at the VLM sites.
- famIoU should not move: contrastive never separated the basket family on pi05 (E54 P2, E68 C2).
- At c = 1.0, watch for query collapse: cores shrinking to a handful of slots (E21).

**First paper-cell chain on SmolVLA.**
- Layout: Entry 1's (11 sites, 7 tables, ~1.5B value parameters).
- Warm-up at separation 2; otherwise the pi05 cell: contrastive 0.05, expert anchor 0.4, VLM pool (1, 0.5), pre-pass; A-phase 10k on libero_90; 5,000 steps per task; value LR 2e-3 → 2e-4; top-t 3072; protection β4, rank mode, corefrac.
- Five tasks (front-5: envs 4, 6, 9, 2, 7), as pi05's development runs.
- Instrument: retention triangle at every task boundary, 25 episodes × 4 paired seeds per cell, 10 actions per chunk. The audit covers all ten tasks; its solo sites (E14, V13) test whether the reduced-layout certificates carry over.

The question is whether the staged recipe reproduces pi05's shape on SmolVLA before any recalibration. On pi05, earlier tasks held their level through the sequence (prior-task mean 69.8 at block 5 against a diagonal of 65.6), where naive sequential training falls to zero. The main risk (Entry 1) is write-mask saturation at the VLM sites, which see one state token per sample. Absolute success needs SmolVLA's own bars, still to come.

**Zero-shot floor.** The libero_90 base on all ten libero_10 envs, same instrument (pi05: 10.6, single seed, 50-action chunks). It shows how much of any later score is adaptation.

Result (12 Nov 26): **7.2** mean over 4 seeds. Per env in train order: e4 0, e6 0, e9 0, e2 2, e7 0, e0 4, e8 0, e1 0, e3 0, e5 66. Every task but e5 (book into the caddy) is at or near zero; e5 is largely solved by the libero_90 base alone, so its later scores say little about adaptation.

### Entry 3 addendum (13 Nov 26): results

**Contrastive sweep** (separation 2; famIoU / bgIoU / mean core50 / min-task effnum, bgIoU ÷ core50 ×10⁻⁵ in brackets):

| c | E4 | E8 | E14 | V5 | V9 | V13 |
|---|---|---|---|---|---|---|
| 0 | 0.052 / 0.011 / 364 / 263 (3.1) | 0.079 / 0.011 / 285 / 336 (4.0) | 0.100 / 0.021 / 439 / 637 (4.7) | 0.250 / 0.058 / 215 / 179 (27.2) | 0.236 / 0.043 / 242 / 215 (17.6) | 0.202 / 0.054 / 938 / 277 (5.8) |
| 0.05 | 0.106 / 0.026 / 551 / 554 (4.8) | 0.094 / 0.025 / 522 / 690 (4.9) | 0.138 / 0.055 / 1129 / 894 (4.9) | 0.204 / 0.043 / 827 / 843 (5.2) | 0.189 / 0.053 / 1084 / 1041 (4.9) | 0.202 / 0.080 / 1832 / 2168 (4.4) |
| 0.2 | 0.110 / 0.028 / 581 / 593 (4.8) | 0.097 / 0.027 / 563 / 725 (4.9) | 0.141 / 0.058 / 1178 / 928 (4.9) | 0.204 / 0.044 / 827 / 880 (5.3) | 0.187 / 0.053 / 1101 / 1092 (4.9) | 0.201 / 0.081 / 1831 / 2201 (4.4) |
| 1.0 | 0.110 / 0.029 / 592 / 601 (4.9) | 0.100 / 0.028 / 578 / 740 (4.9) | 0.142 / 0.058 / 1197 / 930 (4.9) | 0.205 / 0.044 / 831 / 885 (5.3) | 0.189 / 0.054 / 1110 / 1096 (4.8) | 0.202 / 0.081 / 1841 / 2212 (4.4) |

- **No dose response above 0.05.** From 0.05 to 1.0 expert cores grow 5–7% with a flat ratio, and the VLM sites move by about 1%. No collapse at 1.0. The term acts as on/off, not as a dial.
- **c = 0 splits the towers, as pi05's E68 C2 did.**
  - Expert: the ratio falls (E4 −35%, E8 −18%, E14 −4%) and E4's famIoU halves, contrary to the pre-registered read that famIoU would not move. But every core falls below the 400 floor, and E4's min effnum drops to 263.
  - VLM: footprints collapse (V5/V9 core50 ~200), the ratio worsens 3.6–5× and famIoU rises. VLM min effnum (179–277) nearly matches pi05's C2 (158–276).
- **Decision:** keep c = 0.05; the axis is closed.

**Full-layout certificate** (`cell_s2_seq5`, warm-up at separation 2, audit on all ten tasks; * = shared table):

| Site | E4* | E6* | E8* | E10* | E12 | E14 | V5* | V7* | V9* | V11* | V13 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| famIoU | 0.134 | 0.103 | 0.115 | 0.116 | 0.121 | 0.140 | 0.211 | 0.205 | 0.188 | 0.193 | 0.207 |
| bgIoU | 0.035 | 0.030 | 0.035 | 0.036 | 0.045 | 0.060 | 0.045 | 0.049 | 0.053 | 0.066 | 0.089 |
| core50 | 752 | 615 | 678 | 737 | 942 | 1239 | 839 | 954 | 1116 | 1428 | 2006 |
| min effnum | 741 | 624 | 627 | 791 | 752 | 1062 | 960 | 945 | 1306 | 1583 | 2323 |

- **Passes every pi05 clause.** Expert bgIoU 0.030–0.060, core50 615–1,239, min effnum 624–1,062; VLM min effnum 945–2,323.
- **The reduced-layout certificates carry over.**
  - The solo sites E14 and V13 come out ~10% broader than in the reduced layout, with ~10% more overlap and the same ratio (4.9, 4.4). Take ~10% as the run-to-run spread of a certificate.
  - The shared expert sites (E4, E8) have cores 30–36% larger than the same sites solo, with the same ratio.

**Retention triangle** (five tasks; 25 episodes × 4 paired seeds per cell; bold = just trained):

| After block | e4 | e6 | e9 | e2 | e7 | Row mean |
|---|---|---|---|---|---|---|
| b1 | **82** | | | | | 82.0 |
| b2 | 85 | **83** | | | | 84.0 |
| b3 | 87 | 72 | **84** | | | 81.0 |
| b4 | 75 | 76 | 82 | **85** | | 79.5 |
| b5 | 73 | 72 | 83 | 86 | **91** | 81.0 |
| zero-shot | 0 | 0 | 0 | 2 | 0 | 0.4 |

- **Fit.** Every task goes from a 0–2 floor to 82–91 when trained (diagonal mean 85.0). Final row 81.0.
- **Retention.** The four earlier tasks average 78.5 at the end against 83.5 just after training (−5.0). Paired by start state, just-trained → final:

  | Task | Change | Lost / gained | McNemar p |
  |---|---|---|---|
  | e4 | −9 | 15 / 6 | 0.08 |
  | e6 | −11 | 19 / 8 | 0.05 |
  | e9 | −1 | 10 / 9 | 1.0 |
  | e2 | +1 | 10 / 11 | 1.0 |
  | pooled | — | 54 / 34 | 0.04 |

  e6 dropped when e9 was trained (83 → 72), and e4 when e2 was trained (87 → 75).

  *(Correction, 3 Dec 26: the pairing by start state above is not reliable. Until 3 Dec, LiberoEnv advanced its layout counter on every reset, including the resets it and the vector env make after a success, so the same seed did not give the same layouts in two checkpoints once an episode in the batch had succeeded. The success rates stand; these per-episode counts and McNemar tests do not. Fixed in `72589283`.)*
- **Against pi05.** pi05's five-task run held its earlier tasks level: prior-task mean 69.8 at block 5, against a diagonal of 65.6. SmolVLA fits each task much better but leaks on its two oldest tasks. Absolute levels are not comparable: 10 actions executed per chunk here, 50 on pi05; the SmolVLA paper gives 82.8 vs 51.8 for those settings.
- **Not yet interpretable without SmolVLA baselines.** Naive sequential training shows how much forgetting the memory prevents; the joint fine-tune and the specialists show how far 81 sits from the ceiling.

---
## Entry 4 - 13 Nov 26 (SmolVLA baselines; the ten-task memory run)

**Why.** The five-task chain (Entry 3) cannot be read without SmolVLA's own bars: how much forgetting the memory prevents (naive sequential) and how far it sits from the ceiling (joint fine-tune, specialists).

**Common to every row.** From the SmolVLA libero_90 base; the headline instrument (25 episodes × 4 paired seeds, 10 actions per chunk); all ten libero_10 tasks, except naive sequential, which runs the five-task order so its triangle sits beside the chain's.

**LoRA settings.**
- **Placement as pi05's baselines:** attention q/k/v/o and MLP gate/up/down in all 16 layers of both towers, plus the state/action/time projections. That is 229 modules, 5 of them inert: VLM layer 15's q/o/MLP, whose outputs SmolVLA never reads. HF's default (the expert's q/v only) would be a weak baseline.
- **α = r** (gain 1), replacing pi05's untuned α = r/4.
- **Per task as pi05's rows:** 5,000 steps, batch 32, AdamW, LR linear to LR/10, optimizer rebuilt per task. Specialists are one-task runs of the same trainer as naive sequential, so the two share one recipe.
- **LR by calibration.** LR ∈ {3e-5, 1e-4, 3e-4, 1e-3} at ranks 32 and 256 (the ends of the sweep), as specialists on e4 and e1 (two of the hardest tasks on pi05). Evaluated on seeds 5000/6000, outside the instrument's 1000–4000. Rule: the best mean over the two tasks. If both ranks peak at the same LR, or within ~5 points of it, that LR applies to every LoRA row; otherwise the choice comes back for discussion.

**Rows.**

| Row | Training | Evaluation |
|---|---|---|
| Specialists r32 / r64 / r128 / r256 | one adapter per task, on that task's demos | own task |
| Naive sequential r128 | one adapter through the five tasks in order | retention triangle |
| Multitask LoRA r128 | one adapter on all ten tasks jointly, 50k steps (pi05's multitask length) | all ten |
| Joint fine-tune | all weights on all ten tasks, 50k steps, batch 32, warmup 4k (the stage-1 recipe) | all ten |

r256 extends the sweep upward because the memory's just-trained mean is 85: if r128 specialists land below it, the bracket would not close (pi05 needed r512 above r128 for the same reason, E64).

**Pre-registered reads.**
- **Naive sequential:** earlier tasks fall to near zero within a block or two (pi05: 0 from block 2). Substantial retention here would weaken the memory's retention claim on SmolVLA.
- **Specialists:** success rises with rank. The memory's equivalent specialist rank is where its per-task mean lands on the ladder (pi05: ~r45).
- **Joint fine-tune:** the highest row (pi05: 79.7), with multitask LoRA just below it (pi05: 77.1).

**Ten-task memory run.** The sequential stage and triangle from `cell_s2_seq5`'s A-phase, all ten tasks.
- Its first five blocks repeat the five-task chain up to GPU nondeterminism, which gives a measured noise level for the triangle.
- The later blocks show whether the leak on the oldest tasks grows with more tasks behind them.

### Entry 4 addendum (16 Nov 26): results

**LR calibration** (specialists on e4 and e1, seeds 5000/6000; mean success over the two tasks). Both ranks peak at 1e-3, so the rule chose 1e-3:

| Rank | 3e-5 | 1e-4 | 3e-4 | 1e-3 |
|---|---|---|---|---|
| r32 | 70.0 | 78.0 | 71.0 | 79.0 |
| r256 | 72.0 | 75.0 | 78.0 | 83.0 |

**LR 1e-3 was unstable for three rows**, which were rerun at lower LRs:
- **r256 specialists:** training diverged on 4 of 10 tasks (envs 9, 7, 0, 3). Their loss rose mid-run and ended at 0.30–0.80, against 0.03–0.08 on stable tasks. Those tasks scored 1, 18, 0 and 14.
- **Multitask LoRA:** loss stalled at ~0.4 with gradient spikes, and ended at 0.38 (joint fine-tune: 0.04).
- **Naive sequential:** each later task trained worse (end loss 0.05 on task 1 to 0.26 on task 5).

The calibration (two tasks, 5k steps, top edge of the grid) did not expose this. Reruns: multitask at 1e-4 (pi05's multitask LR), r256 at 3e-4 on all ten tasks, naive sequential at 3e-4. Specialists r32–r128 trained stably at 1e-3 and stand.

All three reruns trained stably:
- **r256 specialists:** every task ended at loss 0.028–0.065, gradient norm 0.13–0.21.
- **Naive sequential:** every task ended at loss 0.030–0.065.
- **Multitask LoRA:** loss fell smoothly from 0.27 at 5k steps to 0.062 at 50k, with gradient norm ≤ 0.39 throughout.

The tables below use the reruns. The 1e-3 rows they replace scored 53.2 (r256), 46.6 (multitask) and 4.4 (naive sequential's final row).

**Ten-task results** (all ten envs; 25 episodes × 4 paired seeds; 10 actions per chunk):

| Row | e4 | e6 | e9 | e2 | e7 | e0 | e8 | e1 | e3 | e5 | Mean |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Specialists r32 (task identity given) | 82 | 83 | 84 | 97 | 69 | 82 | 78 | 85 | 100 | 99 | 85.9 |
| Specialists r64 | 90 | 74 | 86 | 94 | 69 | 87 | 84 | 86 | 96 | 92 | 85.8 |
| Specialists r128 | 91 | 72 | 88 | 98 | 69 | 75 | 76 | 86 | 96 | 94 | 84.5 |
| Specialists r256 (LR 3e-4) | 77 | 76 | 88 | 96 | 71 | 78 | 80 | 81 | 99 | 95 | 84.1 |
| **Memory, sequential (after all ten tasks)** | 70 | 76 | 79 | 77 | 74 | 81 | 77 | 86 | 98 | 99 | **81.7** |
| Joint fine-tune (all weights) | 73 | 59 | 86 | 91 | 74 | 76 | 61 | 85 | 97 | 94 | 79.6 |
| Multitask LoRA r128 (LR 1e-4) | 67 | 73 | 80 | 90 | 67 | 52 | 49 | 78 | 92 | 74 | 72.2 |
| Zero-shot | 0 | 0 | 0 | 2 | 0 | 4 | 0 | 0 | 0 | 66 | 7.2 |

**Five-task comparison** (envs 4, 6, 9, 2, 7):

| Row | e4 | e6 | e9 | e2 | e7 | Mean |
|---|---|---|---|---|---|---|
| Memory, five-task run (final row) | 73 | 72 | 83 | 86 | 91 | 81.0 |
| Memory, ten-task run (row 5) | 72 | 76 | 82 | 83 | 90 | 80.6 |
| Specialists r32 | 82 | 83 | 84 | 97 | 69 | 83.0 |
| Specialists r128 | 91 | 72 | 88 | 98 | 69 | 83.6 |
| Joint fine-tune | 73 | 59 | 86 | 91 | 74 | 76.6 |
| Naive sequential r128 (LR 3e-4, final row) | 0 | 0 | 0 | 0 | 53 | 10.6 |
| Zero-shot | 0 | 0 | 0 | 2 | 0 | 0.4 |

**Ten-task memory triangle** (bold = just trained; last column = mean over earlier tasks):

| After task | e4 | e6 | e9 | e2 | e7 | e0 | e8 | e1 | e3 | e5 | Earlier |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | **90** | | | | | | | | | | — |
| 2 | 84 | **79** | | | | | | | | | 84.0 |
| 3 | 89 | 79 | **83** | | | | | | | | 84.0 |
| 4 | 80 | 78 | 89 | **83** | | | | | | | 82.3 |
| 5 | 72 | 76 | 82 | 83 | **90** | | | | | | 78.2 |
| 6 | 72 | 72 | 79 | 84 | 86 | **77** | | | | | 78.6 |
| 7 | 76 | 81 | 81 | 79 | 88 | 85 | **73** | | | | 81.7 |
| 8 | 73 | 73 | 76 | 73 | 68 | 80 | 69 | **93** | | | 73.1 |
| 9 | 75 | 66 | 80 | 70 | 72 | 80 | 78 | 87 | **98** | | 76.0 |
| 10 | 70 | 76 | 79 | 77 | 74 | 81 | 77 | 86 | 98 | **99** | 79.8 |

**Naive sequential triangle** (r128, LR 3e-4; bold = just trained; last column = mean over earlier tasks):

| After task | e4 | e6 | e9 | e2 | e7 | Earlier |
|---|---|---|---|---|---|---|
| 1 | **77** | | | | | — |
| 2 | 0 | **76** | | | | 0.0 |
| 3 | 0 | 0 | **86** | | | 0.0 |
| 4 | 0 | 0 | 0 | **94** | | 0.0 |
| 5 | 0 | 0 | 0 | 0 | **53** | 0.0 |

Just-trained mean 77.2. On the same five tasks: memory 85.0 (both runs), specialists r128 83.6. At LR 1e-3 the same cells were 0 and the just-trained mean was 62.2.

**Replicate.** The ten-task run's first five rows repeat the five-task run (same A-phase, seed and settings) to within 3.3 points per cell on average (largest difference 8); row 5 is 80.6 against 81.0. Take ~3 points per cell as the triangle's run-to-run noise.

**Reading against the pre-registered reads.**
- **Naive sequential: confirmed.** Every earlier task scores 0 from block 2 on, as on pi05. The final row is 10.6, against the memory's 81.0.
  - Every task was learned (just-trained mean 77.2, up from 62.2 at 1e-3), so the forgetting is not an optimisation failure.
  - The just-trained scores sit below the memory's on average, most on e7, the last task: 53, against 91 / 90 (memory) and 69 (specialists r128).
- **Specialists do not rise with rank:** r32 85.9, r64 85.8, r128 84.5, r256 84.1 (r256 at LR 3e-4, the others at 1e-3). With a flat ladder the memory has no equivalent specialist rank. Its scores just after training (mean 86.5) match the specialists; its final row (81.7) is 2–4 points below them.
- **Not confirmed: the joint-training rows are the lowest of the trained rows.**
  - The joint fine-tune (79.6) is below the specialists and below the memory's final row, with weak cells on e6 (59) and e8 (61). Its recipe is stage 1's, carried over from pi05's joint row (50k steps at batch 32, SmolVLA's default optimizer: AdamW 1e-4 → 2.5e-6), and may not be optimal for this fine-tune.
  - Multitask LoRA (72.2) is 7.4 points below the joint fine-tune, not just below it (pi05: 2.6 below). Its weakest cells are e0 (52) and e8 (49), and its training loss ended at 0.062, against the joint fine-tune's 0.04.
  - Order on SmolVLA: specialists 84–86, memory's final row 81.7, joint fine-tune 79.6, multitask LoRA 72.2.
- **The leak on the oldest tasks does not grow with more tasks.** Earlier tasks lose −5.0 points on average at five tasks and −5.3 at ten. It is uneven: e4 −20 and e7 −16 at ten tasks, the rest within ±7. e4's drop replicates across the two runs (−9 and −18 at row 5); e6's five-task drop does not (−11 and −3).

---
## Entry 5 - 19 Nov 26 (sixty new tasks in a random order: the first scaled sequence)

**Why.** Paper 1 item 1: scale the sequence from 10 to 30–60 tasks and measure acquisition, retention and the protected-slot statistics as functions of the number of tasks K. On pi05, unrelated cores overlap at ~0.024 per pair, so the share of a new task's reads outside every earlier core should fall as ~(1 − 0.024)^(K−1): 0.80 at K = 10, 0.30 at K = 50. The point where the write rule stops finding unprotected slots has never been measured.

**Tasks.** libero_ext: 60 new tasks in 27 scenes built in the LIBERO simulator, 30 single-step and 30 two-step, 50 scripted-expert demos each (`dataset_gen.md` §2–3b). The libero_90 base scores 1.0% on them zero-shot (only "turn on the faucet" 2/5 and "lift the alphabet soup" 1/5 above zero), so nearly all later success is adaptation.

**Run `cell_s2_ext60_rand1`.** The ten-task run's settings (`cell_s2_seq10`) except:
- **Same starting point:** cell_s2_seq5's A-phase, i.e. the separation-2 router warm-up with its values filled on libero_90.
- **Data:** libero_ext; 5,000 steps per task, 300,000 in all.
- **Order:** a random permutation of the 60 tasks, `random.Random(1).shuffle(list(range(60)))`, recorded with the task names in `cluster/jobs/smolvla/configs/ext60_order_rand1.json`. It happens to hold 15 two-step tasks in each half.
- **In-run loss matrix:** after every task, the paired-noise flow-matching MSE on every task seen so far (16 batches of 16 per task, frames and noise seeded per task). This is the pi05 instrument, computed on the live policy rather than reloaded checkpoints.
- **Logging:** every 100 steps; per-task slot reads and updates (`memory_by_task/`); and the protection store and IDF at every boundary (`sequential_state.pt`). Every boundary checkpoint is kept, for rollout evaluation afterwards.

Rollout evaluation follows training, from the boundary checkpoints, per the Paper 1 plan: the just-trained task at every boundary, and the full retention row every fifth task (25 episodes × 4 paired seeds, 10 actions per chunk).

**Code.** The run's Python is at `caef6ed`. That commit fixes a crash of the in-run loss eval found by `smoke_ext60`: usage diagnostics in eval mode mixed CPU indices with stale GPU weights. The job log's header shows `c6fd236`, which is read when the job starts; the fixed source was compiled by the run's own import at 00:44 on 19 Nov.

The loss eval costs ~27 s per seen task per boundary, ~14 h over the run on top of ~100 h of training.

*Update (27 Nov 26): restarted on v6 data.*
- On 21 Nov the run was stopped after 7 of its 60 tasks, because libero_ext v1 failed its learnability check (`dataset_gen.md` §3c).
- It restarts as `cell_s2_ext60v6_rand1` (`configs/cell_s2_ext60v6_rand1.sh`, smoke-tested by `smoke_ext60_v6.sh`) on libero_ext v6 (§3d–3f).
  - v6 demos use one hand-orientation mode per task and start exactly as an evaluation episode does.
  - A 12-task specialist panel scored a mean of 73, against 57 on v4.
- Every other setting is unchanged, the task order included.
- Task 59 (open the top drawer and put the popcorn in it) comes second in the order. Expect it to stay weak: its specialist reaches 18 at 5k steps and 52 at 15k.

*Update (27 Nov 26, later): 20 tasks first.*
- Before it trained, the 60-task run was replaced by its first 20 tasks, `cell_s2_ext20v6_rand1`. This gives a K = 20 point (double the ten-task runs) at a third of the cost, so the setup can be iterated on before committing to 60.
- **Settings:** identical to the 60-task run. It uses the full libero_ext_v6, so the normalisation stats match. It is exactly the 60-task run's first third: 9 one-step and 11 two-step tasks from 17 of the 27 scenes, including the drawer opening (2nd) and the stove (13th).
- **Evaluation:**
  - **In training:** after each task, besides the loss matrix, 20 rollouts of the just-trained task (seed 1000), as an in-run check of acquisition.
  - **Afterwards:** the full retention triangle from the boundary checkpoints. Every row is scored on every task seen so far, 25 episodes × 4 paired seeds, with one job per seed (stage `triseed`) running alongside training.
- The pre-registered reads above apply for K ≤ 20.

**Pre-registered reads.**
- **Acquisition.** If the memory has room for 60 tasks, the just-trained task's success stays near the ten-task diagonal (86.5) throughout; its own-task loss right after training stays flat in K. A fall in either with K, at the fixed 5,000-step budget, is the saturation signal item 2 calibrates.
- **Retention.** On libero_10, earlier tasks lost ~5 points whether 5 or 10 tasks followed. If that holds, the final row's mean over earlier tasks sits within ~5 points of their just-trained mean. In loss terms, drift (own-task loss from just-trained to final) grows with the number of tasks trained after (pi05 ten-task mean +28.5%).
- **Protection statistics** (computed afterwards from `memory_by_task/` and `sequential_state.pt`):
  - the protected fraction rises with K;
  - ω_K, the share of task K's read mass outside every earlier core, falls roughly as (1 − overlap)^(K−1).
  The K at which acquisition starts to fall, set against ω_K and the protected fraction there, is the first estimate of the detector threshold.
- **Task order.** A single random order cannot separate the effect of K from that of particular tasks. The scenes share fixtures, so related tasks are scattered through the sequence. A grouped order is the planned second run.

### Entry 5 addendum (29 Nov 26): results of the 20-task run

`cell_s2_ext20v6_rand1`, all 20 tasks trained.
- **Evaluation:** in-run rollouts of the just-trained task (20 episodes, seed 1000), and the full retention triangle (210 cells, 25 episodes × 4 paired seeds each).
- **Specialists:** one LoRA (rank 128, 5k steps) per task at LR 1e-3, each scored at 25 episodes × 2 seeds. The three that diverged were rerun at LR 3e-4.
- **Analysis scripts** (`scripts/vla_analysis/`): `ext_triangle.py`, `ext_memory_stats.py`, `ext_bleed.py`, `ext_leak.py`.

**Acquisition: passes.** The just-trained (diagonal) success does not fall with K.
- The diagonal mean is 67.0 over the 20 tasks: 60.9 for the first ten, 73.1 for the last ten.
- Just-trained MSE is flat: 0.1076 for the first ten, 0.1001 for the last ten.
- The ten-task diagonal of 86.5 was on libero_10's tasks, so the specialists are the fair ceiling here.
- The in-run instrument agrees on average: 68.0 against the diagonal's 67.0. Per task it is noisy (up to ±23 points, e.g. task 3: 95 against 72).
- No saturation shows at K ≤ 20, even with ω_K down to 0.47 and 30–39% of each table protected.

**Against the specialists.** Tasks are in training order; the LR 1e-3 score of a diverged specialist is in brackets.

| task | 26 | 59 | 23 | 9 | 2 | 5 | 18 | 43 | 47 | 22 | 57 | 25 | 19 | 10 | 3 | 11 | 29 | 37 | 15 | 35 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| specialist | 26 | 50 (0) | 92 | 16 | 60 | 94 (48) | 32 (0) | 52 | 96 | 38 | 84 | 98 | 64 | 58 | 98 | 100 | 14 | 100 | 66 | 100 |
| memory diagonal | 37 | 54 | 98 | 15 | 74 | 98 | 30 | 58 | 97 | 48 | 61 | 99 | 56 | 52 | 72 | 93 | 30 | 97 | 74 | 97 |
| memory final row | 6 | 27 | 70 | 0 | 1 | 83 | 4 | 0 | 67 | 55 | 38 | 94 | 37 | 26 | 1 | 69 | 10 | 77 | 63 | 97 |

- **Right after training, the memory matches the per-task ceiling.** Its diagonal averages 67.0, against 66.9 for the specialists, and is at or above the specialist on 11 of the 20 tasks.
- **The final row does not.** It averages 41.2, 25.6 points below the specialists, and beats the specialist only on task 22.
- **LR 1e-3 diverged on 3 of the 20 specialists** (59, 5 and 18). For example, 59's loss went from 0.28 to 1.42 by 2k steps and 18's grad norm reached 39.
  - At LR 3e-4 all three trained cleanly (final loss 0.07–0.08) and scored 50, 94 and 32, against 0, 48 and 0.
  - The other 17 trained cleanly at LR 1e-3.

**Retention: fails** the pre-registered read (within ~5 points).
- Final row: the earlier tasks score 38.3, against 65.4 just after training, a loss of 27.1 points. Per seed the loss is 23.6–29.1.
- At K = 10 (row 10) the loss was already 8.9 (libero_10: ~5).
- Worst tasks, diagonal → row 20: task 2: 74 → 1; task 3: 72 → 1; task 43: 58 → 0; task 26: 37 → 6; task 23: 98 → 70; task 47: 97 → 67.
- Tasks that held: task 25: 99 → 94; task 22: 48 → 55; task 5: 98 → 83.
- Loss drift (own-task MSE, just-trained → final): mean +41.7%, median +36.7%, +2.4 points per task trained after. pi05's ten-task mean was +28.5%; the tasks here with 1–9 tasks after them average ~+26%.
- Success loss does not grow steadily with the number of tasks trained after. Grouped by 1–5, 6–10, 11–15 and 16–20 tasks after, the mean changes are −29, −13, −40 and −25. Particular later tasks do the damage.

**Retention triangle** (25 episodes × 4 paired seeds per cell; columns are tasks in training order; bold = just trained; last column = mean over earlier tasks):

| After task | 26 | 59 | 23 | 9 | 2 | 5 | 18 | 43 | 47 | 22 | 57 | 25 | 19 | 10 | 3 | 11 | 29 | 37 | 15 | 35 | Earlier |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | **37** |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | — |
| 2 | 32 | **54** |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | 32.0 |
| 3 | 29 | 42 | **98** |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | 35.5 |
| 4 | 34 | 41 | 92 | **15** |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | 55.7 |
| 5 | 30 | 45 | 96 | 5 | **74** |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | 44.0 |
| 6 | 33 | 43 | 96 | 5 | 69 | **98** |  |  |  |  |  |  |  |  |  |  |  |  |  |  | 49.2 |
| 7 | 33 | 43 | 98 | 5 | 66 | 97 | **30** |  |  |  |  |  |  |  |  |  |  |  |  |  | 57.0 |
| 8 | 25 | 39 | 94 | 7 | 48 | 96 | 34 | **58** |  |  |  |  |  |  |  |  |  |  |  |  | 49.0 |
| 9 | 36 | 47 | 98 | 7 | 38 | 94 | 22 | 58 | **97** |  |  |  |  |  |  |  |  |  |  |  | 50.0 |
| 10 | 35 | 36 | 100 | 6 | 39 | 95 | 20 | 59 | 91 | **48** |  |  |  |  |  |  |  |  |  |  | 53.4 |
| 11 | 14 | 36 | 97 | 4 | 22 | 95 | 18 | 62 | 84 | 53 | **61** |  |  |  |  |  |  |  |  |  | 48.5 |
| 12 | 25 | 35 | 97 | 3 | 13 | 97 | 13 | 48 | 82 | 41 | 55 | **99** |  |  |  |  |  |  |  |  | 46.3 |
| 13 | 26 | 31 | 94 | 1 | 8 | 97 | 12 | 48 | 82 | 47 | 75 | 97 | **56** |  |  |  |  |  |  |  | 51.5 |
| 14 | 27 | 38 | 95 | 5 | 6 | 95 | 5 | 48 | 88 | 38 | 59 | 98 | 53 | **52** |  |  |  |  |  |  | 50.4 |
| 15 | 24 | 34 | 90 | 0 | 3 | 95 | 2 | 38 | 87 | 37 | 48 | 97 | 41 | 54 | **72** |  |  |  |  |  | 46.4 |
| 16 | 30 | 21 | 88 | 0 | 0 | 82 | 7 | 39 | 69 | 43 | 47 | 92 | 41 | 44 | 10 | **93** |  |  |  |  | 40.9 |
| 17 | 22 | 28 | 85 | 0 | 1 | 84 | 6 | 29 | 87 | 52 | 48 | 98 | 46 | 44 | 11 | 87 | **30** |  |  |  | 45.5 |
| 18 | 21 | 21 | 81 | 0 | 3 | 79 | 6 | 11 | 84 | 43 | 34 | 95 | 40 | 34 | 2 | 89 | 16 | **97** |  |  | 38.8 |
| 19 | 10 | 22 | 70 | 0 | 2 | 71 | 3 | 12 | 75 | 48 | 38 | 94 | 45 | 35 | 0 | 77 | 17 | 94 | **74** |  | 39.6 |
| 20 | 6 | 27 | 70 | 0 | 1 | 83 | 4 | 0 | 67 | 55 | 38 | 94 | 37 | 26 | 1 | 69 | 10 | 77 | 63 | **97** | 38.3 |

**Protection statistics.** These are computed per value table, because shared sites (V5+V7, V9+V11, E4+E6, E8+E10) have one store; this reproduces the run's u = 1 store exactly.
- A task's core is 2.6% of a table on average.
- Pairwise overlap is m = 0.046, against pi05's 0.024.
- ω_K (the share of task K's reads outside every earlier core) is 0.91 at K = 3, 0.69 at K = 10 and 0.47 at K = 20. That is slightly above the independence prediction (1 − m)^(K−1) of 0.66 and 0.41, because the cores also overlap one another.
- The protected fraction while task K trains is 18% (VLM) / 25% (expert) at K = 10, and 30% / 39% at K = 20.
- As pre-registered, the protected fraction rises and ω_K falls. Acquisition has not fallen yet, so this run gives no detector threshold.

**Where the forgetting goes.** Only the memory values train (1.51B parameters), so all of it comes through value writes.
1. **The protection leak.** In rank mode the update set is always the top 3072 read slots per site. When a batch reads fewer unprotected slots than that, protected (u = 1) slots fill the rest and are written at full rate.
   - The leak is 0 for tasks 2–8. From task 9 on it is 2.5–14.3% of the update events of the six one-step tasks (47, 25, 11, 37, 15, 35), whose batches read narrowly, and 0% for every other task.
   - Over the run it is 2.8% of all update events.
   - Rows of leaking tasks cost the earlier tasks −3.7 points per row, against −2.3 for the others (r = −0.40 over 19 rows).
   - The largest single drop: task 3 (bbq sauce into the bottom drawer) fell 72 → 10 in the row of task 11 (tomato sauce into the middle drawer), whose leak was 11%.
   - Entry 6 tests whether the leak causes these drops.
2. **The unprotected tail.** Only each task's core-50 slots (half its read mass) are protected. The other half takes later tasks' writes.
   - This is the −2.3 per row of the non-leaking rows.
   - Task 2's decay from 74 to 0 over eleven rows has no single large write behind it: by bleed, its biggest drops rank 9th and 14th of 15 among its later tasks.
- **Conflict, not overlap.** Write bleed (the share of a task's reads on slots a later task updated) barely predicts the drops (r = −0.18); what matters is whether the writes conflict. Task 22 (cookies into the middle drawer) took the run's largest bleed, from task 11 (also the middle drawer; 0.096), and gained 6 points.

**Task order.** The sharpest drops came from related pairs: the same fixture with a different target (tasks 3 and 11, the drawers). The scattered random order spreads such pairs through the sequence, and a grouped order would bring them together.

## Entry 6 - 29 Nov 26 (the 20-task run continued from task 15 with the protection leak closed)

**Why.** In `cell_s2_ext20v6_rand1` (Entry 5; results to follow there) the earlier tasks lost ~20 points by row 17, against a pre-registered ~5. The protection rule leaks:
- In rank mode the update set is the top `tfidf_top_t` = 3072 read slots per site, ranked by TF-IDF × (1 − u)^4. When a batch reads fewer than 3072 slots outside the prior cores, protected slots (u = 1, score 0) fill the rest of the set and are written at full rate (known since E42).
- The leak was 0 for tasks 2–8. From task 9 on it took 2.5–14% of the update events of the six one-step tasks (47, 25, 11, 37, 15, 35), whose batches read narrowly, and 0% of every other task's.
- The rows of the leaking tasks cost the earlier tasks most: −4.4 points per row on average, against −2.3 for the others (r = −0.52 between leak share and the row's mean change, 18 rows). Task 3 (bbq sauce into the bottom drawer) fell 72 → 10 in the row where task 11 (tomato sauce into the middle drawer) trained with an 11% leak.

**Run `cell_s2_ext20v6_rand1_hv15`.** The original run's boundary-15 state (checkpoint, protection store, IDF), continued with tasks 16–20 (11, 29, 37, 15, 35) and one change:
- `--protect_hard_u=1.0`: u = 1 slots are removed from candidacy, so a narrow batch's update set shrinks instead of filling with protected slots. Everything else is unchanged.
- Locally (CPU, 3 steps per task) the resumed tasks put 0 update events on u = 1 slots, against 10.96% for task 11 in the original.
- **Evaluation:** the in-run current-task rollouts (20 episodes, seed 1000) and loss matrix, as in the original; triangle rows 16 and 20 at 25 episodes × 4 seeds (`TRI_ROWS`), against the original's same rows.

**Pre-registered reads.**
- **Leak causal for the collapses.** Task 3 at row 16 stays near its row-15 value (72; original 10). The four leaking tasks' rows cost the earlier tasks no more than the non-leaking rows (original −2.3 per row).
- **Cost to acquisition.** A shrunken update set could slow the narrow tasks. If the veto is cheap, tasks 11, 37, 15 and 35 finish within ~10 points of the original's diagonal (93, 96, 84, and its in-run 100 for task 35).
- **Net.** Row 20's mean over tasks 1–19 is above the original's. If it is not, the leak was not the main channel and the unprotected tail (the ~−2.3 per row that remains) is.

*Second arm (30 Nov 26): veto at u ≥ 0.25.*
- **Why.** The first arm's leak was 0 for all five tasks, yet on the first two seeds of row 16 task 3 still fell to 16 and 20 (original 8 and 8).
  - Task 11's writes no longer touched task 3's core (5.8% of task 3's read mass in the original, now 0).
  - They still reached 9.5% of task 3's read mass, all in its unprotected tail (original 11.6%).
  - So a conflicting later task can collapse an earlier one through the tail alone. (Full first-arm results to follow.)
- **Run `cell_s2_ext20v6_rand1_hv15t25`.** The first arm with `--protect_hard_u=0.25`.
  - With corefrac usefulness this vetoes every slot an earlier task read at least a quarter as often as its core-50 boundary: 81% of a task's read mass, against 51% for the core-50.
  - It would leave 2.2% of task 3's read mass under task 11's writes (9.6% at u = 1).
  - The cost: 71% of each value table is vetoed while task 16 trains and 76% by task 20 (31% and 35% at u = 1).
  - Evaluation as the first arm: in-run rollouts, loss matrix, triangle rows 16 and 20 at 25 episodes × 4 seeds.
- **Pre-registered reads.**
  - **Tail causal.** Task 3 at row 16 stays near its row-15 value (72).
  - **Capacity.** The five new tasks' in-run and diagonal success within ~10 points of the original's (in-run 80, 25, 100, 85, 100). A larger fall means three-quarters of the table locked starves new tasks. Since the vetoed share at K = 60 would approach 1, protection alone would then not reach 60 tasks at this table size.
  - **Net.** Row 20's mean over tasks 1–19 above both the original's (38.3) and the first arm's.

### Entry 6 addendum (30 Nov 26): first-arm results

`cell_s2_ext20v6_rand1_hv15` (veto at u = 1), tasks 16–20 retrained from the original's boundary 15. Rows 16 and 20 are scored at 25 episodes × 4 paired seeds; all three runs share row 15. Script: `scripts/vla_analysis/ext_veto.py` (veto scan and write exposure).

**The leak is closed.** u = 1 slots take 0.00% of the update events of all five tasks (`ext_leak.py`; original: 11% for task 11).

**Retention is unchanged.**

| | original | veto at u = 1 |
|---|---|---|
| Tasks 1–15, change from row 15 to row 16 (task 11 trained) | −7.3 | −7.1 |
| Task 3 at row 16 (72 at row 15) | 10 | 21 |
| Tasks 1–15, change from row 16 to row 20 | −6.9 | −9.4 |
| Row 20, mean over tasks 1–19 | 38.3 | 38.8 |

- Per seed, row 20's prior mean differs from the original's by −4.0 to +3.8.
- Task 3 still collapses (72 → 21).
- Damage moves rather than shrinks. Task 22 (cookies into the middle drawer) ends at 25 against 55 in the original, while tasks 11, 29 and 37 end higher (82, 21, 93 against 69, 10, 77).

**Acquisition is unaffected.**
- Just-trained success: task 11 at row 16, 91 against 93; task 35 at row 20, 92 against 97.
- In-run rollouts (20 episodes): 85, 50, 95, 65, 100 against 80, 25, 100, 85, 100.
- Just-trained MSE is within +0.0044 of the original's on all five tasks.

**Why the veto did not save task 3: the tail.** Task 3's read mass on slots that task 11 updated, by task 3's own usefulness band (core: u = 1; mid: 0.25 ≤ u < 1; tail: u < 0.25):

| | core | mid | tail | total |
|---|---|---|---|---|
| original | 5.8% | 6.0% | 5.7% | 17.4% |
| veto at u = 1 | 0 | 4.6% | 4.9% | 9.5% |

- The veto took task 11's writes off task 3's core, but they still reached 9.5% of its reads through the unprotected half of its read mass.

**The loss matrix does not see the collapse.**
- In the original, task 3's MSE rose only from 0.112 just after training to 0.119 at boundary 16, while its success fell from 72 to 10.
- The mean drift of the earlier tasks at boundary 20 is +37.5%, against +41.7% in the original.

**Against the pre-registered reads.**
1. **Leak causal for the collapses: fails.** Task 3 at row 16 is 21, not near 72. Task 11's row costs the earlier tasks as much as in the original (−7.1 against −7.3), not the −2.3 of the non-leaking rows.
2. **Cost to acquisition: passes.** Every new task is within ~10 points of the original's success, except task 15's in-run score (65 against 85). That score is a single 20-episode measurement, and at row 20 task 15 scores 66 against 63.
3. **Net: fails.** Row 20 is 38.8 against 38.3, within seed noise.

**Reading.** Closing the leak is hygiene: it removes core writes at no cost to acquisition, and the veto stays on. It is not the channel for task 3. *(Correction, 2 Dec 26: for task 37 the leak is the cause; see the next addendum.)* A conflicting later task collapses an earlier one through the earlier task's unprotected tail, as the second arm (veto at u ≥ 0.25) tests.

### Entry 6 addendum (30 Nov 26): second-arm results

`cell_s2_ext20v6_rand1_hv15t25` (veto at u ≥ 0.25), tasks 16–20 retrained from the original's boundary 15. Rows 16 and 20 are scored at 25 episodes × 4 paired seeds; all three runs share row 15.

**What the veto did.**
- u = 1 slots take 0.00% of the update events of all five tasks.
- Task 11's writes reach 2.4% of task 3's read mass, all in its tail (original 17.4%, first arm 9.5%; band split as in the first-arm addendum).
- Task 11 updates 7,375 slots per site, against 15,867 in the original.
- By the veto scan, 71% of each value table is vetoed while task 16 trains and 76% while task 20 trains.

**Retention: a little better, mostly within noise.** Mean over tasks 1–15 unless stated.

| | original | veto at u = 1 | veto at u ≥ 0.25 |
|---|---|---|---|
| Change from row 15 to row 16 (task 11 trained) | −7.3 | −7.1 | −3.5 |
| Change from row 16 to row 20 | −6.9 | −9.4 | −9.1 |
| Change from row 15 to row 20 | −14.2 | −16.5 | −12.6 |
| Task 3 at row 16 / row 20 (72 at row 15) | 10 / 1 | 21 / 5 | 43 / 27 |
| Task 22 at row 20 (37 at row 15) | 55 | 25 | 24 |
| Row 20, mean over tasks 1–19 | 38.3 | 38.8 | 40.1 |

- Row 20's mean over tasks 1–19 differs from the original's by −0.8 to +4.6 per seed.

Rows 16 and 20 of both arms (the original's are in Entry 5's triangle; bold = just trained; last column = mean over earlier tasks):

| Veto, after task | 26 | 59 | 23 | 9 | 2 | 5 | 18 | 43 | 47 | 22 | 57 | 25 | 19 | 10 | 3 | 11 | 29 | 37 | 15 | 35 | Earlier |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| u = 1, 16 | 20 | 26 | 90 | 0 | 0 | 85 | 4 | 40 | 75 | 34 | 46 | 94 | 37 | 44 | 21 | **91** |  |  |  |  | 41.1 |
| u = 1, 20 | 13 | 21 | 80 | 0 | 3 | 82 | 6 | 5 | 59 | 25 | 33 | 94 | 30 | 19 | 5 | 82 | 21 | 93 | 66 | **92** | 38.8 |
| u ≥ 0.25, 16 | 33 | 27 | 87 | 0 | 1 | 87 | 4 | 30 | 82 | 39 | 44 | 96 | 44 | 53 | 43 | **84** |  |  |  |  | 44.7 |
| u ≥ 0.25, 20 | 13 | 20 | 78 | 0 | 1 | 89 | 5 | 14 | 67 | 24 | 36 | 91 | 34 | 34 | 27 | 67 | 11 | 96 | 54 | **97** | 40.1 |

- The veto halves task 11's damage (row 16), but the earlier tasks lose more than in the original over tasks 17–20.
- Small exposures still do large damage.
  - Task 3 lost 29 points at row 16 to writes reaching 2.4% of its reads.
  - Task 22 fell from 37 to 24 although each of the five new tasks wrote on only 1.7–3.1% of its reads. In the original, task 22 ranged 37–55 over rows 10–20.
  - In the original, task 11 (the same middle drawer) wrote on 28.6% of task 22's reads, and task 22 rose (37 → 43 at row 16, 55 at row 20). Those writes likely helped it, and the veto removes them along with the harmful ones (Entry 5: conflict, not overlap).

**Acquisition: success holds, loss does not.**
- In-run rollouts (20 episodes): 85, 25, 100, 80, 90 against 80, 25, 100, 85, 100 in the original.
- Just-trained success: task 11 at row 16, 84 against 93; task 35 at row 20, 97 against 97.
- Just-trained MSE is higher on all five tasks: mean 0.121 against 0.089 (+36%), by 0.024–0.041 per task.
- The mean drift of the earlier tasks at boundary 20 is +30.1%, against +41.7% in the original and +37.5% in the first arm.

**Against the pre-registered reads.**
1. **Tail causal: fails as stated, holds in direction.** Task 3 at row 16 is 43, not near 72. Across the three runs, its exposure to task 11's writes (17.4%, 9.5%, 2.4%) orders its row-16 success (10, 21, 43).
2. **Capacity: passes on success, not on loss.** All five in-run scores are within ~10 points of the original's. Each task ends training at a loss about a third higher, a cost that success does not yet show at the 5,000-step budget.
3. **Net: passes nominally.** Row 20 is 40.1, above both 38.3 and 38.8, but the margin over the original (+1.8) is within seed noise.

**Reading.**
- Vetoing three-quarters of each table barely improves retention: over tasks 16–20 the earlier tasks lose 12.6 points against 14.2.
- The share of an earlier task's reads that later writes reach does not account for the damage on its own. A likely reason is not yet measured: with half as many slots in the update set, each written slot moves further. *(Measured 2 Dec 26: in absolute terms arm 2's moved slots moved 1.8–2.6× as far in the VLM tables and 1.2–1.3× in the expert ones; total movement per VLM table was about equal to the original's, so the same movement was concentrated on fewer slots.)*
- Protection alone will not carry the sequence to 60 tasks at this table size. By K = 20 it already locks three-quarters of each table and raises every new task's loss, for a gain within noise.

### Entry 6 addendum (2 Dec 26): diagnostics, and memory values swapped between boundary checkpoints

**Why.** Neither arm explained the collapses. The pi05 diagnostics were run on the 20-task run (routing geometry, write exposure, slot displacement, chunk error and jitter on demo states, off-trail rollout states), and then memory values were swapped between adjacent boundary checkpoints to locate the damage.

**Scripts** (`scripts/vla_analysis/`): `ext_value_swap.py`, `ext_swap_report.py`, `ext_action_probe.py`, `ext_displacement.py`.

**Rollouts in this addendum** ran on the desk PC, 10 actions per chunk, with the object layout pinned to the episode number. This matters because `LiberoEnv` resets itself when an episode succeeds, which advances its layout counter. So the cluster triangle's "paired" seeds do not see the same layouts across checkpoints after the first success. Success rates are unaffected; episode-level pairing is not reliable. *(Fixed 3 Dec 26, `72589283`: a layout now advances only at a seeded reset, the start of an episode in lerobot-eval, so a given seed gives the same layouts whatever succeeded before; `tests/envs/test_libero_init_states.py`. Evaluations from then on are paired; earlier ones are not.)*

**1. Routing and exposure do not explain it.**
- Read overlap (weighted IoU) between tasks is 0.057 on libero_10 (ten tasks), 0.061 on the first ten new tasks and 0.057 on all 20.
- Share of an earlier task's reads on slots a later task wrote: 23.7% (libero_10), 29.6% (first ten), 43.2% (all 20). Across the 19 earlier tasks it predicts loss drift (r = 0.73) but not success change (−0.17). Loss drift does not predict success change (−0.06).
- Success loss splits by task type, not by exposure or drift:

  | Type | n | Just trained | Final | Relative loss | Loss drift |
  |---|---|---|---|---|---|
  | One-step | 8 | 88.0 | 72.2 | −16% | +46.7% |
  | Two-step | 11 | 49.0 | 13.6 | −73% | +38.1% |

- Mean one-row success change over the 190 (earlier, later) pairs, by victim type and whether the later task is one of the six that leaked core writes (47, 25, 11, 37, 15, 35):

  | Victim | Non-leaking writer | Leaking writer |
  |---|---|---|
  | One-step | +0.1 (se 0.9, n = 35) | −4.0 (1.2, n = 32) |
  | Two-step | −2.5 (0.8, n = 67) | −3.9 (1.4, n = 56) |

**2. Demo states barely show task 3's collapse (72 → 10 at row 16, after task 11).**
- Chunk error on random demo frames (executed 10 actions): 0.072 → 0.076 for task 3, a few percent like the tasks that did not collapse. Jittered states and images: same.
- Read-mass-weighted slot movement for task 3: 8.8% over all its reads (original), 5.0% and 1.6% in the arms; the other nine tasks checked moved 6–13%, so task 3 is unremarkable. pi05's collapses were tied to 44–55% core drift; here core movement is 6.2%, 0 and 0.
- The damage is visible at the first frame of the episode. At frame 0 of task 3's demos the chunk error is 0.075 before task 11, 0.24 after, 0.136 in arm 2; at frames 5–160 it is within 0.03 of the before value. Random demo frames average this away.
- On 25 rollout start states, the policy after task 11 differs from the one before by a mean squared action difference of 0.164 at the first policy call and 0.001–0.014 at later calls (arm 1: 0.159; arm 2: 0.048). Expert read mass on the slots task 11 wrote is 22% at that call and 12% from the fourth call on.
- This first-move shift does not generalise: over the 15 earlier tasks its size does not predict the success change at row 16 (r = −0.56 with task 3, +0.33 without it), and for the pairs below the first-move shift is no larger than later steps'.
- Failures after task 11 are missed first grasps: 18 of 25 rollouts missed it after, 3 of 25 before (of task 3's 22 pre-pinning failures, 16 missed).

**3. Value swaps.** Success; the before and after policies are the boundaries either side of the writer; only memory values are swapped (25 episodes for task 3 ← 11, 100 for the others; tail and unread = read less than a quarter as often as the victim's core boundary, or never).

  | | 3 ← 11 | 26 ← 57 | 37 ← 35 |
  |---|---|---|---|
  | Victim | two-step | two-step | one-step |
  | Expert reads on slots the writer wrote (core / mid / tail) | 0 / 3.8 / 6.3% | 0 / 3.4 / 6.5% | 0.1 / 5.8 / 6.9% |
  | VLM reads (core / mid / tail) | 12.7 / 8.6 / 4.9% | 0 / 2.7 / 5.0% | 25.3 / 16.8 / 8.2% |
  | Before | 16/25 | 35 | 94 |
  | After | 4/25 | 14 | 78 |
  | After, expert values restored | 15/25 | 37 | 87 |
  | After, VLM values restored | 4/25 | 20 | 90 |
  | After, expert tail + unread restored | 13/25 | 37 | 90 |
  | After, expert core + mid restored | 3/25 | 24 | 84 |
  | After, VLM core + mid restored | — | — | 94 |
  | After, VLM tail + unread restored | — | — | 79 |

- All three drops reproduced (McNemar p = 0.002, 0.001, 0.002).
- **3 ← 11 and 26 ← 57: expert tail and unread slots.** Restoring the expert values, or only their tail and unread slots, recovers the task (after against restored: p = 0.007 and < 0.001; expert tail p = 0.022 and < 0.001). The core never leaks in the expert tower here. Core and mid slots alone recover nothing for task 3 and little for task 26 (24 against 14, p = 0.08). Restoring the VLM values does nothing.
- **37 ← 35: VLM core and mid slots.** Restoring those 8,301 slots recovers it fully (94 against 78, p = 0.002); the VLM tail does not (79). The writer's leak is in the VLM: the arms that close it leave task 37 at 93 and 96 at row 20, against 77 in the original. Restoring expert values also moves it up (87, p = 0.16; tail 90, p = 0.04), but less, and the VLM core + mid swap alone is already full.
- The leak does not always matter: task 11 wrote 12.7% of task 3's VLM core reads and restoring the VLM values does nothing.
- Expert tail exposure is nearly equal in the three pairs (6.3–6.9%) while the damage is not (12 of 16, 21 of 35, 16 of 94 lost): what is written matters, not how many reads it reaches.
- Swapping the expert values the other way (before policy, after values) gives 4/25 for task 3. It is the same policy as the VLM-restored one, so it is not separate evidence.
- **Selection.** The pairs were chosen for their large drops, so they are not a sample of the typical forgetting. 47 ← 57, the largest drop among one-step victims with no leak (91 → 84 on the cluster), did not reproduce: 92 and 88 of 100, p = 0.42.

**Reading.**
- Two mechanisms cover these three pairs: the expert tail (writes to slots the earlier task rarely reads, which no veto tested reaches) for the two-step victims, and leaked VLM core and mid writes for the one-step one.
- The leak is addressed for pairs of the second kind by the hard veto at u = 1. It did not reduce the loss of the one-step tasks among tasks 1–15 (row 15 → 20: −7.4 original, −13.2 arm 1, −11.4 arm 2; n = 5), so it does not by itself account for that group.
- Not established: whether these account for the remaining forgetting, or why two-step tasks lose so much more. One-step victims lost success on average only in rows with leaking writers (above), which fits; two-step victims also lost it to writers that did not leak.
- The first-move effect is shown for task 3 only.

*Agreed (3 Dec 26): the leak is patched in all later runs* with the hard veto at τ = 1 (`--protect_hard_u=1.0`, as in the first arm). It blocks writes only to slots with u = 1, the union of earlier tasks' core-50 sets (51% of a task's read mass; 31% / 35% of each table while tasks 16 / 20 train), and leaves every other slot writable at the usual (1 − u)⁴ ranking. τ = 1 is the mildest setting of the veto; lower τ blocks more.

## Entry 7 - 3 Dec 26 (back to the dataset: a pretraining set that covers the sequence)

**Why.** Checking what our tasks share with libero_90 showed that the dataset was not what `dataset_gen.md` §2 says. Its novelty check counted an object as seen if any LIBERO suite used it, but the pretraining data is libero_90 alone. Against libero_90:
- 14 of the first run's 20 tasks have an object or fixture in their goal that libero_90 never contains (white storage box, popcorn, short fridge, macaroni and cheese, cookies, ramekin, bbq sauce, salad dressing, bowl drainer), and 2 are in arenas it never uses (coffee table, plain tabletop);
- by role, 51 of the 60 tasks use a primitive, subject, target or arena that no libero_90 goal does.

libero_10, whose retention held, is built entirely from libero_90's scenes, objects and motions. So the libero_ext results so far mix forgetting with tasks whose ingredients the pretrained backbone and the frozen routers have never seen.

**Agreed design.** Pretraining and sequence are disjoint as whole tasks, but every primitive (On, In, Open, Close, TurnOn, TurnOff, Lifted), subject (the object moved or the fixture operated), target and arena (room type) of a sequential task's goal appears in the pretraining set. Distractors may be new. libero_90 and libero_ext are mixed and the split resampled to meet this.

**The split** (`scripts/libero_tasks/coverage_split.py`, seed 0; `coverage_split_s0.json`):
- Pool: libero_90's 90 tasks and libero_ext's 60, less one libero_90 task with no demonstrations in our libero_90 dataset (LIVING_ROOM_SCENE2 "pick up the butter and put it in the basket"; libero_90 always trained on 89 tasks).
- Each element of each sequential task is in at least 2 pretraining tasks.
- Tasks that share an instruction in the libero_90 dataset (12 instructions, 2–3 task files each, episodes pooled without a scene label) stay in pretraining.
- Sequence: 60 tasks, 30 from libero_90 and 30 from libero_ext, 27 of them two-step (27 is the most these constraints allow with an even mix), in a random order. Pretraining: 89 tasks, 59 from libero_90 and 30 from libero_ext.
- Drawn at random among the splits that satisfy this (a MILP with a random objective and the counts fixed as constraints).

**Datasets** (`scripts/datasets/build_libero_mix.py`): `libero_mix_s0_pre` and `libero_mix_s0_seq` keep the same 133-entry task table (libero_90's 73 instructions at 0–72, libero_ext's 60 at 73–132). Four libero_90 instructions that the dataset words as their file names are renamed to the env's wording, so a sequential task is trained and evaluated under one instruction. *(Correction, 5 Dec 26: the libero_90 env gives the policy the file-name wording (LIBERO's task language comes from the file name), which the dataset already used; the rename changed the datasets to the wording inside the BDDL files. The sequential suite (`libero_mix_s0`, Entry 8) therefore gives each task its dataset instruction, so training and evaluation still match. Two pretraining tasks carry the BDDL wording; neither is evaluated.)*

**Runs.** The pretraining stages of the paper cell, with libero_90 replaced by `libero_mix_s0_pre`:
- stage 1 (`configs/mix_s0_base.sh`): `smolvla_base`, all weights, no memory, 50k steps, bs 32, as the libero_90 base;
- warm-up, audit and A-phase (`configs/cell_s2_mix_s0.sh`): settings as `cell_s2_seq5`, with the audit on all 60 sequential tasks instead of libero_10's ten.

The sequential stage needs support for a sequence that spans two env suites (libero_90 and libero_ext) before it can run.

## Entry 8 - 5 Dec 26 (the first 20 sequential tasks of the coverage split)

**Run `cell_s2_mix_s0_seq20`** (`configs/cell_s2_mix_s0_seq20.sh`): the first 20 tasks of the split's order (12 from libero_90, 8 from libero_ext, 13 two-step), from this split's own A-phase (`cell_s2_mix_s0`, Entry 7: the audit on all 60 sequential tasks passed the gate at every site). Settings as the libero_ext 20-task run (`cell_s2_ext20v6_rand1`): 5,000 steps per task, the in-run loss matrix, 20 in-run rollouts of the just-trained task, the full retention triangle at 25 episodes × 4 seeds; plus the hard veto at τ = 1 (agreed 3 Dec), and paired layouts (the LiberoEnv fix of 3 Dec).

**Envs.** The 60 sequential tasks come from two LIBERO suites, so they are registered as one fused suite, `libero_mix_s0` (`src/lerobot/envs/libero_ext/suites/libero_mix_s0.json`, written by `scripts/libero_tasks/make_mix_suite.py`): the tasks in order (env id = position), each with its own BDDL and init-state files and its dataset's instruction, and a 520-step episode limit (libero_90's own is 400).

**Baseline: per-task LoRA specialists** (`configs/mix20_spec_r128_lr3e4.sh`) for the same 20 tasks: from this split's stage-1 base (memory-free), rank 128, α = r, 5,000 steps, LR 3e-4 → 3e-5 for every task (at 1e-3, 3 of the 20 libero_ext specialists diverged), each scored on its own env of `libero_mix_s0` at 25 episodes × seeds 1000 and 2000.

### Entry 8 results (8 Dec 26): 20-task coverage-split run, baselines, and diagnostics

**Zero-shot floor** (`smolvla_mix_s0_base/stage1/050000`, 25 episodes × 4 paired seeds `1000..4000` on `libero_mix_s0` envs 0–19): **0.05%** (1 of 2,000 episodes; 0% on 19 of 20 tasks, 1.0% on env 12).

**LoRA specialists** (`mix20_spec_r128_lr3e4`, all 20 tasks, 0 divergences, end loss 0.026–0.085, max grad norm 0.22–0.83): **81.4%** mean across the 20 tasks (libero_90 12 tasks: **90.3%**; libero_ext 8 tasks: **68.0%**).

**Retention triangle (`cell_s2_mix_s0_seq20`, 20 of 20 rows, 25 episodes × 4 paired seeds per cell; columns = tasks `pos:env` in training order):**

| row | 1:0 | 2:1 | 3:2 | 4:3 | 5:4 | 6:5 | 7:6 | 8:7 | 9:8 | 10:9 | 11:10 | 12:11 | 13:12 | 14:13 | 15:14 | 16:15 | 17:16 | 18:17 | 19:18 | 20:19 | prior mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 79 | | | | | | | | | | | | | | | | | | | | -- |
| 2 | 79 | 94 | | | | | | | | | | | | | | | | | | | 79.0 |
| 3 | 88 | 93 | 85 | | | | | | | | | | | | | | | | | | 90.5 |
| 4 | 85 | 95 | 71 | 98 | | | | | | | | | | | | | | | | | 83.7 |
| 5 | 86 | 92 | 76 | 99 | 89 | | | | | | | | | | | | | | | | 88.2 |
| 6 | 89 | 97 | 79 | 97 | 92 | 91 | | | | | | | | | | | | | | | 90.8 |
| 7 | 84 | 89 | 77 | 99 | 83 | 93 | 92 | | | | | | | | | | | | | | 87.5 |
| 8 | 86 | 89 | 62 | 98 | 92 | 94 | 87 | 85 | | | | | | | | | | | | | 86.9 |
| 9 | 85 | 91 | 71 | 99 | 93 | 95 | 95 | 86 | 94 | | | | | | | | | | | | 89.4 |
| 10 | 85 | 95 | 58 | 100 | 90 | 93 | 92 | 81 | 91 | 28 | | | | | | | | | | | 87.2 |
| 11 | 74 | 92 | 71 | 93 | 90 | 98 | 87 | 93 | 92 | 26 | 84 | | | | | | | | | | 81.6 |
| 12 | 76 | 90 | 72 | 96 | 91 | 92 | 91 | 87 | 93 | 33 | 88 | 92 | | | | | | | | | 82.6 |
| 13 | 71 | 87 | 68 | 98 | 91 | 96 | 84 | 96 | 88 | 25 | 91 | 96 | 100 | | | | | | | | 82.6 |
| 14 | 75 | 86 | 73 | 98 | 85 | 94 | 89 | 95 | 88 | 25 | 91 | 92 | 97 | 76 | | | | | | | 83.7 |
| 15 | 68 | 84 | 70 | 95 | 89 | 91 | 90 | 90 | 91 | 18 | 87 | 92 | 96 | 66 | 99 | | | | | | 80.5 |
| 16 | 60 | 86 | 65 | 92 | 90 | 94 | 90 | 87 | 85 | 20 | 90 | 95 | 92 | 67 | 100 | 52 | | | | | 80.9 |
| 17 | 71 | 86 | 66 | 97 | 93 | 93 | 84 | 95 | 90 | 18 | 90 | 95 | 94 | 69 | 95 | 55 | 94 | | | | 80.7 |
| 18 | 82 | 82 | 60 | 97 | 92 | 89 | 86 | 95 | 84 | 21 | 88 | 91 | 96 | 68 | 98 | 57 | 0 | 86 | | | 75.6 |
| 19 | 74 | 84 | 60 | 94 | 95 | 92 | 88 | 97 | 83 | 14 | 88 | 95 | 97 | 60 | 98 | 56 | 0 | 87 | 70 | | 75.7 |
| 20 | 68 | 77 | 66 | 92 | 93 | 91 | 83 | 96 | 58 | 18 | 84 | 97 | 94 | 62 | 100 | 50 | 1 | 84 | 69 | 96 | 72.8 |

**Summary numbers (4 paired seeds):**
- **Acquisition (diagonal, all 20 tasks):** **84.2%** vs LoRA specialists **81.4%** (+2.8; in-run 20-episode rollouts 82.8%). No acquisition saturation across positions (first 10 tasks just-trained MSE 0.0924, last 10 0.1022, slope +0.00035/position; tasks 17–20 diagonal 94, 86, 70, 96 vs specialists 92, 94, 42, 94).
- **Retention:**
  - Row 10 (first 9 prior tasks): **87.2%** vs diagonal 89.7% (**−2.4 points**).
  - Row 17 (prior tasks 1–16, before mirror-twin task 18): **80.7%** vs diagonal 83.6% (**−2.9 points**; per-seed −1.5 to −5.5).
  - Row 20 (all 19 prior tasks): **72.8%** vs diagonal 83.6% (**−10.8 points / −13% relative**; per-seed −8.4 to −12.4; all 20 tasks at row 20 = **74.0%**).
  - Row 20 excluding env 16 (`94 → 1`, −93 points, accounting for −4.9 of the −10.8 point mean drop): **76.8%** vs diagonal 83.0% (**−6.2 points / −7.5% relative**; per-seed −3.6 to −8.2).

**Per-task summary (diagonal → row 20, paired McNemar over 100 episodes):**

| pos | env (ds) | suite | type | spec | diag | final | diff | +g/-l | p | drift % |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0 (113) | libero_ext | 2-step | 82 | 79 | 68 | −11 | +17/−28 | 0.135 | +23.3 |
| 2 | 1 (57) | libero_90 | 1-step | 94 | 94 | 77 | −17 | +4/−21 | 0.001 | +126.6 |
| 3 | 2 (116) | libero_ext | 2-step | 72 | 85 | 66 | −19 | +10/−29 | 0.003 | +19.8 |
| 4 | 3 (62) | libero_90 | 2-step | 98 | 98 | 92 | −6 | +2/−8 | 0.109 | +88.4 |
| 5 | 4 (77) | libero_ext | 2-step | 92 | 89 | 93 | +4 | +11/−7 | 0.481 | +28.2 |
| 6 | 5 (52) | libero_90 | 2-step* | 90 | 91 | 91 | 0 | +9/−9 | 1.000 | +88.9 |
| 7 | 6 (25) | libero_90 | 1-step | 94 | 92 | 83 | −9 | +4/−13 | 0.049 | +96.5 |
| 8 | 7 (106) | libero_ext | 1-step | 84 | 85 | 96 | +11 | +14/−3 | 0.013 | +39.9 |
| 9 | 8 (41) | libero_90 | 1-step | 84 | 94 | 58 | −36 | +2/−38 | 0.000 | +68.8 |
| 10 | 9 (132) | libero_ext | 2-step | 36 | 28 | 18 | −10 | +10/−20 | 0.099 | +50.4 |
| 11 | 10 (127) | libero_ext | 2-step | 68 | 84 | 84 | 0 | +16/−16 | 1.000 | +18.8 |
| 12 | 11 (22) | libero_90 | 1-step | 88 | 92 | 97 | +5 | +7/−2 | 0.180 | +86.8 |
| 13 | 12 (63) | libero_90 | 2-step | 80 | 100 | 94 | −6 | +0/−6 | 0.031 | +59.5 |
| 14 | 13 (67) | libero_90 | 2-step | 78 | 76 | 62 | −14 | +13/−27 | 0.038 | +25.7 |
| 15 | 14 (12) | libero_90 | 2-step | 98 | 99 | 100 | +1 | +1/−0 | 1.000 | +15.0 |
| 16 | 15 (74) | libero_ext | 2-step | 68 | 52 | 50 | −2 | +24/−26 | 0.888 | +5.4 |
| 17 | 16 (43) | libero_90 | 2-step | 92 | 94 | 1 | −93 | +0/−93 | 0.000 | +199.8 |
| 18 | 17 (59) | libero_90 | 2-step | 94 | 86 | 84 | −2 | +10/−12 | 0.832 | +9.1 |
| 19 | 18 (81) | libero_ext | 1-step | 42 | 70 | 69 | −1 | +20/−21 | 1.000 | +1.3 |
| 20 | 19 (10) | libero_90 | 1-step | 94 | 96 | 96 | -- | -- | -- | 0.0 |

*\*Env 5 (`KITCHEN_SCENE8_put_the_right_moka_pot_on_the_stove`) is tagged `two_step: true` in `coverage_split_s0.json` because its BDDL `(:goal)` has two atoms, but `(Turnon flat_stove_1)` is already true in `(:init)`. Both raw and operational counts are shown below.*

**Breakdown by suite and task type (earlier tasks 1–19):**

| Group | n | Specialist | Just trained | Final | Change | Relative | Loss drift |
|---|---|---|---|---|---|---|---|
| All earlier | 19 | 80.7 | 83.6 | 72.8 | −10.8 | −13% | +55.4% |
| libero_ext | 8 | 68.0 | 71.5 | 68.0 | −3.5 | −5% | +23.4% |
| libero_ext one-step | 2 | 63.0 | 77.5 | 82.5 | +5.0 | +6% | +20.6% |
| libero_ext two-step | 6 | 69.7 | 69.5 | 63.2 | −6.3 | −9% | +24.3% |
| libero_90 | 11 | 90.0 | 92.4 | 76.3 | −16.1 | −17% | +78.6% |
| libero_90 excl. env 16 | 10 | 89.8 | 92.2 | 83.8 | −8.4 | −9% | +66.5% |
| Operational one-step (incl. env 5) | 7 | 82.3 | 88.3 | 81.6 | −6.7 | −8% | +72.7% |
| Operational two-step (excl. env 5) | 12 | 79.8 | 80.8 | 67.7 | −13.2 | −16% | +45.3% |
| Operational two-step excl. env 16 | 11 | 78.7 | 79.6 | 73.7 | −5.9 | −7% | +31.2% |

**Routing, protection, leak, and write exposure (`ext_memory_stats.py`, `ext_veto.py`, `ext_leak.py`, `ext_bleed.py`, `ext_routing_summary.py`):**
- **Core leak:** **0.00%** on every row (19/19 rows with `--protect_hard_u=1.0`). Verified directly in checkpoint safetensors via `ext_displacement.py`: core slot displacement is **0.0%** across every single tested boundary, including 18 tasks later (`010000 → 100000`).
- **Protection and saturation:** mean core size 2.14% of a 65,536-slot table (VLM 2.27%, expert 2.05%; vs 2.6% on `ext20`); pairwise core overlap `m = 0.038` (VLM 0.044, expert 0.033; vs 0.046 on `ext20`); protected table share at K = 20 is **29.6% VLM / 29.1% expert** (vs 30%/39% on `ext20`); writable core share `ω_20 = 0.575` (VLM 0.518, expert 0.622; vs 0.47 on `ext20`), with a single local dip at mirror-twin task 18 (`ω_18 = 0.382`). Veto scan table lock at K = 10/16/20: `τ = 1.00`: 16%/23%/29%; `τ = 0.50`: 30%/41%/50%; `τ = 0.25`: 47%/60%/70%.
- **Routing overlap (weighted IoU):** **0.0483** across all 20 tasks (VLM 0.0475, expert 0.0489; first 10 tasks: 0.0413; vs 0.0569 on `libero_10` and 0.0570 on `ext20`). Slots read by ≥ 15 of 20 tasks: VLM 482–5,088 (`V5`–`V13`), expert 26,197–64,447 (`E4` 26,197, `E6` 38,947, `E8` 55,328, `E10` 56,414, `E12` 63,618, `E14` 64,447).
- **Write exposure (union of later writes on earlier tasks 1–19):** **26.9%** all (core 0.0%, mid 13.5%, tail 13.4%; VLM 31.5% = 0.0/19.4/12.1; expert 23.1% = 0.0/8.6/14.4; first 10 tasks: 18.9%; vs 43.2% on `ext20` and 23.7% on `libero_10`).
- **Loss drift and correlations:** mean loss drift **+55.4%** (median +39.9%, slope +1.34%/task after; libero_90 +78.6%, libero_ext +23.4%). Across the 19 earlier tasks: `r(write exposure, loss drift) = +0.50`, `r(write exposure, success change) = −0.15`, `r(loss drift, success change) = −0.69` (**−0.23** excluding env 16; **−0.19** excluding env 16 and env 8). Across the 190 `(earlier, later)` pairs: bleed mean 0.016, median 0.014, max 0.129 (`16 ← 17`), `r(bleed, one-row drop) = −0.69` (**−0.24** excluding `16 ← 17`; **−0.14** excluding `16 ← 17` and `8 ← 19`).
- **Top one-row drops (paired across 4 seeds, 100 episodes):** `e16 ← e17` (`94 → 0`, −94, `p < 1e-4`, bleed 0.129 rank 1/3, wIoU VLM 0.600 / expert 0.587), `e8 ← e19` (`83 → 58`, −25, `p < 1e-4`, bleed 0.060 rank 1/11, wIoU 0.145 / 0.106), `e2 ← e7` (`77 → 62`, −15, `p = 0.036`, bleed 0.044 rank 1/17, wIoU 0.102 / 0.120), `e2 ← e3` (`85 → 71`, −14, `p = 0.016`, bleed 0.002 rank 17/17, wIoU 0.031 / 0.042; bounced back to 76–79 on rows 5–6), `e2 ← e9` (`71 → 58`, −13, `p = 0.029`). Same-scene compatible pairs absorbed comparable exposure with negligible rollout loss (e.g. `KITCHEN_SCENE10` `e3 ← e14`: wIoU 0.257 / 0.177, exposure 17.3%, −3 points `98 → 95 → 97`; `KITCHEN_SCENE4` `e11 ← e13`: wIoU 0.126 / 0.101, exposure 16.6%, −4 points `96 → 92 → 95`).

**Causal value swaps, displacement, handover, and action probes (desk PC, 100 pinned episodes per condition, seed 1000, `n_action_steps=10`; `ext_value_swap.py`, `ext_displacement.py`, `ext_action_probe.py`):**

1. **Pair 1 — exact mirror-twin collision `e16 ← e17` (`085000 → 090000`):** `e16` (*stack the left bowl on the right bowl and place them in the tray*) and `e17` (*stack the right bowl on the left bowl and place them in the tray*) share `LIVING_ROOM_SCENE4` and are exact word permutations (`VLM wIoU 0.600`, `expert wIoU 0.587`). Slot displacement on `e16`: core **0.0%**, shoulder **32.1%**, tail **33.5%**, all **16.2%** (other 8 tasks: shoulder 7.0–12.7%, all 4.3–6.9%).

   | Condition (`085000 → 090000`, env 16) | Success / 100 | McNemar p vs before | Mean grasp `y` (m) | Grasp L / Mid / R | Mean `init_dy` (20 steps) |
   |---|---|---|---|---|---|
   | `before` (`085000`) | 91 | -- | −0.187 ± 0.011 | 100 / 0 / 0 | −9.41 |
   | `before` + `VLM tail+unread` from after | 78 | 0.019 | −0.180 ± 0.013 | 100 / 0 / 0 | −8.54 |
   | `before` + `VLM mid` from after | 64 | < 0.001 | −0.167 ± 0.021 | 100 / 0 / 0 | −8.32 |
   | `before` + `expert mid` from after | 55 | < 0.001 | −0.165 ± 0.017 | 100 / 0 / 0 | −7.07 |
   | `before` + `expert tail+unread` from after | 44 | < 0.001 | −0.151 ± 0.021 | 100 / 0 / 0 | −6.50 |
   | `after`, expert restored (= VLM mid+tail) | 34 | < 0.001 | −0.145 ± 0.022 | 100 / 0 / 0 | −7.29 |
   | `after`, all `mid` restored (`τ = 0.25`) | 10 | < 0.001 (0.002 vs after) | −0.115 ± 0.034 | 96 / 4 / 0 | −5.25 |
   | `after`, all `tail+unread` restored | 2 | < 0.001 (0.50 vs after) | −0.116 ± 0.027 | 98 / 2 / 0 | −5.80 |
   | `after`, VLM restored (= expert mid+tail) | 0 | < 0.001 | −0.075 ± 0.039 | 69 / 31 / 0 | −3.84 |
   | `after` (`090000`, all 4 bands) | 0 | < 0.001 | 0.000 ± 0.018 | 1 / 99 / 0 | −1.36 |
   | `after` + `HAND_STEPS=40` from `before` (weights untouched) | **51** | < 1e-15 vs after | -- | -- | -- |

   *The initial 20-step lateral action shifts (`before` −9.41 → `after` −1.36, Δ = +8.05) sum nearly linearly across the four single-band injections (`VLM tail` +0.87, `VLM mid` +1.09, `expert mid` +2.34, `expert tail` +2.91; sum +7.21). `after` grasps empty air dead center (`y = 0.000 ± 0.018 m`, 99/100 within `±0.05 m`) rather than switching to the right bowl.*
   - **Per-table single injections into `before` (100 episodes each):** `V5+7` **60/100** (−31, `p = 1.2e-7`, `dy = +1.6 cm`), `E8+10` **75/100** (−16, `p = 0.0025`, `dy = +1.7 cm`), `E4+6` **78/100** (−13, `p = 0.011`, `dy = +1.2 cm`), `E14` **82/100** (−9, `p = 0.078`, `dy = +0.4 cm`), `V13` **87/100** (−4, `p = 0.48`, `dy = +0.1 cm`), `V9+11` **88/100** (−3, `p = 0.61`, `dy = +0.9 cm`), `E12` **92/100** (+1, `p = 1.0`, `dy = +0.5 cm`). Sum of single-table `dy` (+6.4 cm) is 2.9× smaller than combined `after` (+18.7 cm).
   - **Action probes (`ext_action_probe.py`, `libero_90` task 43):** Demo `offsets` `D(after, before)` peaks 3.5–4.2× at the start-state fork (`t = 0`: 0.116, `t = 5`: 0.236, `t = 10`: **0.294**, `t = 20`: 0.117, `t = 40`: 0.083, `t = 80`: 0.070, `t = 160`: 0.097); clean demo MSE 0.089 → 0.197 (`first10` 0.042 → 0.158). On 25-episode harvested rollouts (1,132 states), `before`-rollout states peak at `c1 = 0.288` (`c0 = 0.095`, `c2..c10 = 0.021–0.109`), while `after` off-trail states reach `0.372–0.582` across `c6..c20` (demo 0.125).

2. **Pair 2 — moderate-overlap single-row conflict `e8 ← e19` (`095000 → 100000`):** `e8` (*put the red mug on the plate*) ← `e19` (*put the yellow and white mug on the right plate*; wIoU VLM 0.145 / expert 0.106). Slot displacement on `e8`: core **0.0%**, shoulder **19.1%**, tail **20.1%**, all **9.6%** (vs 3.3–7.0% for 17 other tasks; `e1` also 9.6%).
   - **100-ep paired swaps & handover:** `before` **86**, `after` **58** (+8/−36, `p = 2.5e-5`), `after_expert` **89** (`p = 3.4e-7` vs after; `p = 0.63` vs before), `after_vlm` **79** (`p = 1.0e-4` vs after; `p = 0.21` vs before), `after_all_mid` **80** (`p = 5.9e-5` vs after; `p = 0.33` vs before), `after_all_tail` **87** (`p = 1.1e-6` vs after; `p = 1.00` vs before), `after_hand40` (untouched `100000` with first 40 actions from `before`) **95** (`p = 7.8e-10` vs after; `p = 0.012` vs before).
   - **Kinematics and action probes:** On the 36 lost episodes, initial action bias `(+0.074, +0.054, +0.007)` shifts grasp position by `+5.5 cm X, +3.6 cm Y` (`(-0.207, +0.059) → (-0.152, +0.095)`), causing missed mug grasps and reopen/retry loops (34/36); kept episodes shift in the same direction (`-0.204 → -0.181`) while staying inside the grasp rim. Demo `offsets` `D`: `{0: 0.011, 5: 0.018, 10: 0.014, 20: 0.004, 40: 0.014, 80: 0.006, 160: 0.031}`; clean demo MSE 0.066 → 0.075. On 25-episode harvested rollouts (894 states), `before` states match demo (`c0..c4 = 0.003–0.014`, demo 0.010), while `after` states spike at `c4 = 0.031` and remain 0.019–0.049 across `c7..c48`.

3. **Pair 3 (`e2 ← e7`, `035000 → 040000`) and low-bleed control (`e2 ← e3`, `015000 → 020000`):**
   - `e2 ← e7` (libero_ext 2-step ramekin ← 1-step ramekin; bleed 0.044 rank 1/17; displacement core 0.0%, shoulder 21.9%, tail 29.9%, all 11.7% vs 6.5–8.2% other tasks): reproduces (`before` **79**, `after` **65**, +12/−26, `p = 0.034`), with symmetric tower contributions (`after_expert` **70**, `after_vlm` **70**, matching VLM 11.9% / expert 12.0% exposure). Demo `offsets` `D`: `{0: 0.016, 5: 0.002, 10: 0.002, 20: 0.003, 40: 0.011, 80: 0.004, 160: 0.021}`; clean demo MSE 0.133 → 0.136.
   - `e2 ← e3` (bleed 0.002 rank 17/17, exposure 1.3%, shoulder displacement 3.8%): did not reproduce (`before` **66**, `after` **80**, +25/−11, `p = 0.029`).

4. **18-task cumulative drift on `e1` (`010000 → 100000`, *put the white bowl to the right of the plate*, +126.6% MSE drift):**
   - Slot displacement over 18 subsequent tasks (90,000 steps): 90.1–95.1% of table slots moved (mean relative movement 3.9–4.4× in expert tables, 4.3–11.2× in VLM tables); for `e1` (`ds 57`), core **0.0%**, shoulder **187.6%**, tail **501.4%**, all **125.2%** (`e0`: core 0.0%, shoulder 176.2%, tail 513.4%, all 121.9%).
   - **100-ep paired swaps:** `before` **91**, `after` **82** (+4/−13, `p = 0.049`), `after_expert` **92** (`p = 0.041` vs after; `p = 1.0` vs before), `after_vlm` **74** (`p = 0.096` vs after; `p = 0.0015` vs before), `after_all_mid` (`τ = 0.25`) **78** (`p = 0.52` vs after; `p = 0.019` vs before), `after_all_tail` **92** (`p = 0.041` vs after; `p = 1.0` vs before). Demo `offsets` `D`: `{0: 0.031, 5: 0.029, 10: 0.021, 20: 0.015, 40: 0.016, 80: 0.017, 160: 0.055}`; clean demo MSE 0.094 → 0.105 (`first10` 0.031 → 0.054).
   - **Slot L2 norm growth (`aphase_010000 → 010000 → 100000`):** Whole-table mean slot norm grows from 1.59–1.99 (`aphase`) to 6.38–9.12 (`100000`, p95 10.3–13.4, max 18.3) in expert tables and from 0.88–0.95 (`aphase`) to 4.33–11.36 (`100000`; `V5+7` 11.26, `V9+11` 11.36, p95 26.3, max 46.1) in VLM tables. By `e1` band (`aphase → 010000 → 100000`, read-weighted): expert core 1.88 → 5.43 → 5.43 (1.00×), mid 1.84 → 5.19 → 6.36 (1.23×), tail 1.80 → 4.21 → 8.23 (1.96×), unread 1.71 → 2.17 → 7.43 (3.42×); VLM core 0.95 → 6.43 → 6.43 (1.00×), mid 0.91 → 4.78 → 8.34 (1.75×), tail 0.91 → 2.39 → 9.54 (3.99×), unread 0.91 → 1.17 → 9.05 (7.74×).

**Pretraining retention after 20 sequential tasks (unprotected pretraining slots, 16 verified pretraining tasks from `coverage_split_s0.json`: 8 `libero_90` ids `[0,15,25,34,45,54,62,75]` + 8 `libero_ext` ids `[2,9,13,19,30,35,39,44]`; 25 episodes × 2 paired seeds `1000, 2000`):**

| Group | n | `stage1_050000` (no mem) | `aphase_010000` (pre-seq) | `seq_100000` (post-20) | `aphase → seq` | McNemar p |
|---|---|---|---|---|---|---|
| All pretraining | 16 | 81.8% | 83.0% | 50.9% | −32.1 (+13/−270) | 1.2e-63 |
| libero_90 pretraining | 8 | 88.2% | 89.5% | 64.8% | −24.8 (+6/−105) | 1.8e-24 |
| libero_ext pretraining | 8 | 75.2% | 76.5% | 37.0% | −39.5 (+7/−165) | 2.7e-40 |

- Per-task `aphase → seq_100000` ranged from no loss (`libero_90` id 0: 100 → 100, id 15: 98 → 98; `libero_ext` id 39: 100 → 98) to large drops (`libero_ext` id 44: 100 → 26, id 2: 74 → 0, id 19: 68 → 6; `libero_90` id 62 in `LIVING_ROOM_SCENE4`: 80 → 24, id 75: 50 → 0).
- Tower-swap attribution restoring `aphase_010000` into `seq_100000` (50 pinned episodes each): on `libero_ext` id 44 (scene `S20`, absent from `seq`), `aphase` 50/50 → `seq100k` 11/50, expert restored **36/50** (+26/−1, `p = 4.2e-7`), VLM restored 10/50 (`p = 1.0`); on `libero_90` id 62 (same scene as `e16`/`e17`), `aphase` 38/50 → `seq100k` 12/50, expert restored 10/50 (`p = 0.80`), VLM restored 9/50 (`p = 0.61`).
- Also scored 16 held-out tasks from the remaining sequence pool (`libero_mix_s0` envs `20..59`, 50 episodes/task): `stage1` 6.6%, `aphase` 7.0%, `seq100k` 1.1% (−5.9, `p = 6.4e-11`), driven by the two tasks with nonzero zero-shot transfer (`env 37` `KITCHEN_SCENE4` bottom drawer: 64 → 66 → 0%; `env 20` `LIVING_ROOM_SCENE3` ketchup in tray: 36 → 44 → 16%).

## Entry 9 - 9 Dec 26 (scaling to 40 tasks, and per-slot max-norm projection)

**Why.** Two parallel arms from Entry 8:
1. Scale the Entry 8 recipe (`--protect_hard_u=1.0`, coverage split) from 20 to 40 sequential tasks to measure where retention and capacity sit at K = 40.
2. Test per-slot L2 max-norm projection (`‖row‖₂ ≤ α · R_tensor`) to stop the multi-task random-walk norm growth measured in Entry 8 (`slot_down`/`slot_up` growing as a function of write count `w`, pushing 20-task unprotected tail slots to 1.5× an early task's locked core and inflating VLM `V5+7` `‖down‖ × ‖up‖` ~340× over `aphase`).

**Arm 1 — 40-task run (`cell_s2_mix_s0_seq40`, `configs/cell_s2_mix_s0_seq40.sh`):**
- First 40 tasks of `coverage_split_s0.json` (21 libero_90, 19 libero_ext, 21 two-step; tasks 21–40 add 9 libero_90, 11 libero_ext, 8 two-step).
- Resumed from `cell_s2_mix_s0_seq20`'s boundary 20 (`checkpoints/100000`, extending `online_task_ids` cleanly in `_load_sequential_state` when the completed prefix matches), carrying over `tri` rows 1–20 and running `seq` for tasks 21–40 plus `triseed` for rows 21–40 (25 episodes × 4 paired seeds). All training settings identical to `cell_s2_mix_s0_seq20`.

**Arm 2 — Task-1 auto-calibrated per-slot max-norm cap (`cell_s2_mix_s0_seq20_cap12`, `configs/cell_s2_mix_s0_seq20_cap12.sh`):**
- Identical to `cell_s2_mix_s0_seq20` (same 20 tasks from `cell_s2_mix_s0/aphase/checkpoints/010000`, `--protect_hard_u=1.0`, 5,000 steps/task, full 20×20 4-seed triangle), plus `--slot_max_norm_mode=task1_core_p90 --slot_max_norm_scale=1.2` in `lerobot_sequential_train.py`.
- Mechanism: task 1 trains uncapped on the clean table; at the task-1 boundary, each unique memory value tensor (`slot_down`, `slot_up`, deduplicated across shared-storage groups) records the 90th-percentile L2 norm `R_tensor` of task 1's core (`u ≥ 1`) slots (persisted in `sequential_state.pt` for exact resume). For tasks 2–20, after `optimizer.step()`, every writable row (`u < protect_hard_u`) exceeding `1.2 · R_tensor` is rescaled radially onto the ball `‖row‖₂ = 1.2 · R_tensor` (leaving slot directions free to rotate and locked cores untouched).
- Reference single-write (`w = 1`) core p90 norms measured from `cell_s2_mix_s0_seq20`: expert `down` 5.16 (range 4.23–6.12), expert `up` 4.58 (3.98–5.41); `V5+7` `down` 12.77 / `up` 6.83; `V13` `down` 10.93 / `up` 6.32. At task 1 alone, `1.2 × p90` yields ~5.1 / 4.8 (expert), ~10.3 / 7.0 (`V5+7`), ~5.8 / 4.5 (`V13`).

### Entry 9 results (13 Dec 26)

#### Arm 1 — 40-task scaling (`cell_s2_mix_s0_seq40`, 4 paired seeds, 25 episodes/seed/cell)

**No acquisition saturation through K = 40.** Just-trained diagonal success across all 40 tasks averages **84.7%** (in-run 20-episode rollouts 83.4%): tasks 1–20 average **84.2%**, tasks 21–40 average **85.2%**, and the final decade (tasks 31–40) averages **88.3%**. Just-trained MSE stays flat across the sequence (first 20 tasks 0.0973, last 20 tasks 0.1008; slope +0.00022/position). This holds even as the hard-locked (`u = 1`) share reaches **46.2% VLM / 49.2% expert** at K = 40 (`V5+V7` 43.3%, `V9+V11` 54.5%, `V13` 42.5%, `E4+E6` 47.8%, `E8+E10` 58.5%, `E12` 47.1%, `E14` 48.1%) and writable core share falls to `ω_40 = 0.339` (0.294 VLM, 0.377 expert; minimum `ω_32 = 0.315`, which still acquired at 89%).

**Retention trajectory across K = 1..40 (`triangle_final_4seed.md`):**

| Row (K) | All tasks | Prior tasks (1..K−1) | Prior diagonal | Drop | Relative | Per-seed prior range |
|---|---|---|---|---|---|---|
| 5 | 88.4% | 88.2% | 89.0% | −0.8 | −1% | 85.0–91.0% |
| 10 | 81.3% | 87.2% | 89.7% | −2.4 | −3% | 85.3–88.9% |
| 17 | 81.5% | 80.7% | 83.6% | −2.9 | −4% | 78.2–81.8% |
| 20 | 74.0% | 72.8% | 83.6% | −10.8 | −13% | 70.3–75.8% |
| 25 | 68.8% | 69.3% | 82.7% | −13.4 | −16% | 67.5–70.7% |
| 30 | 64.1% | 62.9% | 83.1% | −20.1 | −24% | 62.1–65.0% |
| 35 | 60.8% | 60.5% | 84.6% | −24.2 | −29% | 59.8–61.1% |
| 40 | 58.2% | **57.9%** | 85.1% | **−27.2** | **−32%** | 54.5–60.2% |

- **Cohort decay:** tasks 1–10 go `83.5%` (diag) → `74.2%` (R20) → `63.9%` (R30) → `43.5%` (R40, −40.0 vs diag); tasks 11–20 go `84.9%` → `73.7%` → `50.5%` → `40.2%` (−44.7); tasks 21–30 go `82.2%` → `77.8%` (R30) → `65.3%` (R40, −16.9); tasks 31–39 go `90.4%` → `85.4%` (−5.0). Overall, the first half (tasks 1–20) drops from `74.0%` at R20 to `41.9%` at R40 (−32.1 over the second 20 tasks), while the second half (21–39) retains `74.8%` vs `86.1%` diagonal (−11.3).

**Breakdown by suite and task type (earlier tasks 1–39, raw BDDL tags; `splits_final_4seed.md`):**

| Group | n | Just trained | Final (R40) | Change | Relative | Loss drift |
|---|---|---|---|---|---|---|
| All earlier | 39 | 85.1% | 57.9% | −27.2 | −32% | +120.4% |
| One-step | 19 | 91.1% | 71.0% | −20.1 | −22% | +134.5% |
| Two-step | 20 | 79.5% | 45.5% | −34.0 | −43% | +107.1% |
| libero_90 | 21 | 92.8% | 59.0% | −33.8 | −36% | +181.0% |
| libero_90 one-step | 13 | 92.8% | 64.8% | −27.9 | −30% | +173.8% |
| libero_90 two-step | 8 | 92.8% | 49.5% | −43.2 | −47% | +192.6% |
| libero_ext | 18 | 76.2% | 56.7% | −19.6 | −26% | +49.8% |
| libero_ext one-step | 6 | 87.3% | **84.3%** | **−3.0** | **−3%** | +49.3% |
| libero_ext two-step | 12 | 70.7% | 42.8% | −27.8 | −39% | +50.1% |

**Same-scene and same-arena collisions dominate total forgetting (all 780 `(earlier, later)` pairs, sum of one-row changes = −1,061 pts):**

| Pair bucket | n | Share of pairs | Mean Δ/pair (se) | Sum Δ | Share of total forgetting |
|---|---|---|---|---|---|
| Exact same scene (all) | 15 | 1.9% | −19.1 (8.6) | −286 | **27.0%** |
| — exact same scene (`libero_90`) | 12 | 1.5% | −23.7 (10.3) | −284 | 26.8% |
| — exact same scene (`libero_ext`) | 3 | 0.4% | −0.7 (1.7) | −2 | 0.2% |
| Different scene, same `libero_90` arena (`KITCHEN` / `LIVING_ROOM`) | 76 | 9.7% | −4.1 (1.2) | −313 | **29.5%** |
| **Combined same-scene + same-arena** | **91** | **11.7%** | **−6.6 (1.8)** | **−599** | **56.5%** |
| Different `libero_90` arena (`KITCHEN` vs `LR`/`STUDY`) | 122 | 15.6% | −1.24 (0.45) | −151 | 14.2% |
| `libero_90` victim ← `libero_ext` writer (cross-suite) | 207 | 26.5% | **+0.19 (0.31)** | **+39** | **−3.7%** |
| `libero_ext` victim ← `libero_90` writer (cross-suite) | 192 | 24.6% | −0.74 (0.39) | −143 | 13.5% |
| `libero_ext` victim ← `libero_ext` writer (different scene) | 168 | 21.5% | −1.23 (0.51) | −207 | 19.5% |
| All non-same-arena pairs | 689 | 88.3% | −0.67 (0.21) | −462 | 43.5% |

- Earlier `libero_90` tasks with a later exact same-scene writer (`n = 10`) drop `94.0% → 35.6%` (−58.4, −62% rel), whereas `libero_90` tasks without one (`n = 11`) retain **`80.3%`** vs `91.6%` diagonal (−11.4, −12% rel). Across all 39 earlier tasks: with later same-scene writer (`n = 13`) `90.1% → 43.0%` (−47.1); without (`n = 26`) `82.7% → 65.4%` (−17.3).
- Twelve of the top 13 discrete one-row drops (`≤ −21` pts) are same-scene or same-arena `libero_90` pairs, and nearly every one ranks 1st or 2nd in write bleed among the victim's later tasks:
  - `e16 ← e17` (row 18, `LIVING_ROOM_SCENE4`, mirror bowls): `94 → 0` (−94, bleed 0.129, rank 1/23).
  - `e6 ← e34` (row 35, `KITCHEN_SCENE2`, middle bowl on plate ← stack front bowl on middle bowl): `87 → 20` (−67, bleed 0.087, rank 1/33).
  - `e30 ← e36` (row 37, `STUDY_SCENE4`, middle book on shelf ← left book on top of shelf): `92 → 25` (−67, bleed 0.069, rank 1/9).
  - `e12 ← e26` (row 27, `KITCHEN_SCENE1` open top drawer + bowl ← `KITCHEN_SCENE10` close top drawer + bowl on top): `95 → 37` (−58, bleed 0.056, rank 1/27); row 27 also drops `e14` (`KITCHEN_SCENE10`, `95 → 68`, −27, rank 1/25) and `e13` (`KITCHEN_SCENE4`, `42 → 21`, −21, rank 2/26).
  - Mug/plate cluster (`LIVING_ROOM_SCENE5/6`): `e19 ← e28` (`91 → 48`, −43, bleed 0.086, rank 1/20), `e28 ← e31` (`92 → 56`, −36, bleed 0.048, rank 1/11), `e8 ← e28` (`55 → 24`, −31, bleed 0.101, rank 1/31), `e8 ← e31` (`29 → 0`, −29, bleed 0.090, rank 2/31), `e8 ← e19` (`83 → 58`, −25, bleed 0.060, rank 3/31). Conversely, the compatible high-bleed same-scene pair `e19 ← e31` (both placing a mug on the right plate in `LIVING_ROOM_SCENE5`, bleed 0.076) gained **+25** (`49 → 74`).
  - `e11 ← e37` (row 38, `KITCHEN_SCENE4`, wine bottle in bottom drawer ← black bowl in bottom drawer): `97 → 72` (−25, bleed 0.061, rank 1/28).
- Beyond discrete collisions, cumulative background drift (−0.67 pts/pair across 689 non-same-arena pairs) continues eroding the oldest tasks—especially two-step `libero_ext` tasks (e.g., `e0`: 79 → 68 at R20 → 41 at R40; `e2`: 85 → 66 → 15; `e10`: 84 → 84 → 35), whereas `libero_ext` one-step tasks stay almost flat (`87.3 → 84.3%`, with `e7` at 97% and `e27` at 98%).

**Routing, leak, displacement, and slot norms at K = 40 (`memory_stats.md`, `routing_final_4seed.md`, `bleed_final_4seed.md`, `leak_final_4seed.md`, `ext_displacement.py`):**
- **Core leak:** **0.00%** on all 39 rows (rows 2–40). Verified directly in checkpoint safetensors (`010000 → 200000`, 38 tasks / 190,000 steps later): `e0`/`e1` core displacement is **0.0%**, shoulder 351.5%/360.9%, tail 812.2%/790.5%, all 221.9%/223.5% (92.2–96.3% of table slots moved; mean relative movement 5.1–6.2× expert, 9.3–17.9× VLM).
- **Routing and write exposure:** mean core size 2.18% (VLM 2.20%, expert 2.17%); pairwise core overlap `m = 0.036` (VLM 0.040, expert 0.032); routing wIoU across all 40 tasks 0.0452 (VLM 0.0428, expert 0.0472). Union write exposure on earlier tasks 1–39 is **28.2%** (core 0.0%, mid 15.7%, tail 12.4%; VLM 29.1%, expert 27.4%). Correlations across the 39 earlier tasks strengthen compared to K = 20: `r(exposure, success change) = −0.56`, `r(exposure, loss drift) = +0.62`, `r(loss drift, success change) = −0.63`; across 780 pairs, `r(bleed, one-row drop) = −0.54` (bleed mean 0.018, median 0.016). Mean loss drift is **+120.4%** (median +66.9%, slope +6.65 points/task after).
- **Random-walk norm scaling through K = 40:** From K = 20 (`seq20`) to K = 40 (`seq40`), whole-table joint slot norms `‖[down, up]‖` grow by ~1.3–1.5× (consistent with `√2` random-walk scaling): VLM `V5+7` 11.26 → 17.22 (p95 36.1, max 58.9), `V9+11` 11.36 → 17.53 (p95 38.0, max 57.6), `V13` 4.33 → 8.46 (p95 25.4, max 56.3); expert 6.38–9.12 → 8.62–11.67 (p95 14.4–18.2, max 19.3–23.7). Mean bilinear LoRA product `‖down‖ · ‖up‖` roughly doubles over the second 20 tasks (`V5+7` 84.8 → 175.5 = 912× `aphase`, `V9+11` 87.0 → 190.7 = 2,012×, `V13` 21.4 → 62.5 = 2,458×; expert 23.2–45.4 → 43.1–77.2 = 31–39× `aphase`). Per-site `e1` read-weighted joint norm (`aphase → 010k → 100k → 200k`): VLM core 0.96 → 6.73 → 6.73 → 6.73 (1.00×), mid 0.92 → 4.96 → 9.52 → 14.48 (2.92×), tail 0.92 → 2.30 → 10.38 → 15.89 (6.91×); expert core 1.92 → 5.34 → 5.34 → 5.34 (1.00×), mid 1.87 → 5.10 → 7.20 → 9.31 (1.83×), tail 1.83 → 3.67 → 8.51 → 11.03 (3.01×).

#### Arm 2 — Task-1 auto-calibrated per-slot max-norm cap (`cell_s2_mix_s0_seq20_cap12` vs uncapped `cell_s2_mix_s0_seq20`, 4 paired seeds)

**Exact calibration and clean double dissociation.** At the task-1 boundary, `1.2 × R_tensor` calibrated to: expert `down` 4.79–5.24 / `up` 4.59–4.86; `V5+7` 10.26 / 7.01; `V9+11` 9.43 / 6.54; `V13` 5.81 / 4.58. Verified directly in `100000/model.safetensors`: every writable (`u < 1`) row obeys its exact cap to 4 decimal places while task-1 locked core slots have `0.00e+00` displacement (core leak 0.00% on 19/19 rows). Routing and protection geometry are identical to uncapped (`ω_20 = 0.575`, locked share 29.6% VLM / 29.1% expert, wIoU 0.0483, write exposure 26.9%).

- **Acquisition parity:** diagonal mean across all 20 tasks is **83.3%** vs uncapped **84.2%** (−0.9, paired +178/−196, `p = 0.38`; in-run 83.2%).
- **Sequential retention significantly worse than uncapped (−7.8 pts at row 20):**

| Metric (row 20, paired across 4 seeds) | Uncapped (`seq20`) | Capped (`seq20_cap12`) | Diff (`cap12 − seq20`) | +gained/−lost | McNemar p |
|---|---|---|---|---|---|
| Diagonal (all 20 tasks) | 84.2% | 83.3% | −0.9 | +178/−196 | 0.38 |
| Row 20 prior mean (tasks 1–19) | **72.8%** (range 70.3–75.8) | **64.9%** (range 63.2–66.7) | **−7.8** | +158/−307 | **4.4e-12** |
| Row 20 prior excl. `e16` (18 tasks) | 76.8% | 68.6% | −8.2 | +158/−306 | 5.9e-12 |
| Earlier one-step (n = 6, raw) | 80.0% | 79.2% | −0.8 | -- | -- |
| Earlier two-step (n = 13, raw) | 69.5% | **58.4%** | **−11.1** | -- | -- |
| Earlier `libero_90` (n = 11) | 76.3% | 69.6% | −6.7 | -- | -- |
| Earlier `libero_ext` (n = 8) | 68.0% | 58.5% | −9.5 | -- | -- |
| Mean loss drift (tasks 1–19) | +55.4% | +73.1% | +17.7 | -- | -- |

- **Exact timing of divergence matches cap-sphere saturation:** Through rows 2–12, `cap12` and uncapped are statistically indistinguishable (row 10: 87.8% vs 87.2%, `p = 0.74`; row 11: 81.9% vs 81.6%, `p = 0.88`; row 12: 82.3% vs 82.6%, `p = 0.84`). Divergence opens cleanly at row 13–14 and widens through row 20: row 13 −2.1 (`p = 0.11`), row 14 −3.8 (`p = 0.0017`), row 15 −3.4 (`p = 0.0079`), row 16 −4.6 (`p = 1.8e-4`), row 17 −8.2 (`p = 5.1e-12`), row 18 −9.1 (`p = 1.0e-15`), row 19 −8.3 (`p = 1.0e-13`), row 20 −7.8 (`p = 4.4e-12`).
- The extra sequential loss is concentrated in **two-step tasks** (−11.1 vs −0.8 on one-step), led at row 20 by `e2` (29 vs 66, −37, `p = 2.5e-8`), `e13` (30 vs 62, −32, `p = 9.1e-6`), `e4` (66 vs 93, −27, `p = 1.4e-6`), `e5` (65 vs 91, −26, `p = 6.2e-6`), `e10` (71 vs 84, −13, `p = 0.041`), `e9` (7 vs 18, −11, `p = 0.019`), and `e11` (88 vs 97, −9, `p = 0.022`). Mirror collision `e16 ← e17` is unchanged (89 → 0).

**Pretraining retention across all Entry 8 and Entry 9 checkpoints (same 16 verified pretraining tasks from `coverage_split_s0.json`, 25 episodes × 2 paired seeds `1000, 2000`):**

| Group | n | `stage1` (no mem) | `aphase` (pre-seq) | `seq20` (100k) | `seq20_cap12` (100k) | `seq40` (200k) | `cap12 vs seq20` (p) | `seq40 vs seq20` (p) |
|---|---|---|---|---|---|---|---|---|
| All pretraining | 16 | 81.8% | 83.0% | 50.9% | **57.0%** | 39.5% | **+6.1** (+132/−83, **0.0010**) | −11.4 (+91/−182, 3.9e-8) |
| `libero_90` | 8 | 88.2% | 89.5% | 64.8% | **69.8%** | 44.0% | +5.0 (+65/−45, 0.070) | −20.8 (+42/−125, 9.0e-11) |
| `libero_ext` | 8 | 75.2% | 76.5% | 37.0% | **44.2%** | 35.0% | **+7.2** (+67/−38, **0.0060**) | −2.0 (+49/−57, 0.50) |

- **`cap12` improves unprotected pretraining retention by +6.1 points overall (`p = 0.0010`)**, rescuing `libero_90` id 62 (`24 → 82%`, +58, `p = 3.0e-8`), `libero_ext` id 44 (scene `S20`, absent from `seq`: `26 → 76%`, +50, `p = 4.6e-6`), and `libero_ext` id 13 (`30 → 52%`, +22, `p = 0.0074`), while hurting `libero_90` id 54 (`72 → 30%`, −42, `p = 1.9e-4`) and `libero_ext` id 39 (`98 → 76%`, −22, `p = 9.8e-4`).
- **At K = 40 (`seq40`), `libero_ext` pretraining retention is statistically flat vs `seq20` (`37.0% → 35.0%`, `p = 0.50`) while `libero_90` drops `64.8% → 44.0%` (−20.8, `p = 9.0e-11`).** The new drops in `seq40` again track exact same-scene writers introduced in tasks 21–40—`libero_90` id 15 (`KITCHEN_SCENE2`, after `e34`): `98 → 0%`; `libero_ext` id 30 (`S14`, after `e39`): `84 → 28%`; plus `libero_90` id 54 (`72 → 4%`) and id 45 (`60 → 20%`). Conversely, two tasks damaged at K = 20 partially recovered at K = 40 despite larger table norms (`libero_ext` id 44 in absent scene `S20`: `26 → 94%`; `libero_90` id 62: `24 → 66%`), while `libero_90` id 0 (98%), id 25 (88%), and `libero_ext` id 39 (94%) remained high.

**Mechanism of the `cap12` double dissociation (4-checkpoint weight and signal-projection audit):**
- **Why `cap12` helps pretraining tasks:** `cap12` roughly halves whole-table bilinear norm growth `mean(‖down‖ · ‖up‖)` relative to uncapped (`V5+7` 43.1 vs 84.8, `V9+11` 39.0 vs 87.0, `V13` 8.7 vs 21.4, `E4+6` 22.1 vs 39.5, `E8+10` 22.3 vs 45.4, `E12` 19.2 vs 28.0, `E14` 16.1 vs 23.2), bounding memory perturbations against the frozen `stage1` backbone.
- **Why `cap12` hurts sequential tasks (radial sphere contraction vs additive superposition):** By task 20, **20–53% of writable (`u < 1`) `slot_up` rows are pinned on the cap sphere** (`E8+10` 52.8%, `E4+6` 48.9%, `V9+11` 47.5%, `V5+7` 38.3%, `E12` 35.1%, `E14` 29.3%, `V13` 20.0%; `slot_down` 10.6–34.8%). Measuring energy-weighted signal retention `(ΔW_final · ΔW_early) / ‖ΔW_early‖²` on unprotected (`u < 1`) mid and tail slots with `‖ΔW_early‖ > 0.5`:

| Table | `cap12` `e0` mid (`down`/`up` → prod) | `mix20` `e1` mid (`down`/`up` → prod) | `seq40` `e1` mid (`down`/`up` → prod) | `cap12` `e0` tail (`down`/`up` → prod) | `mix20` `e1` tail (`down`/`up` → prod) | `seq40` `e1` tail (`down`/`up` → prod) | `cap12` writable `up` at cap |
|---|---|---|---|---|---|---|---|
| `E4+6` | 0.82 / 0.75 (**0.62×**) | 1.00 / 0.93 (0.93×) | 0.97 / 0.87 (0.84×) | 0.69 / 0.60 (**0.41×**) | 0.98 / 0.91 (0.89×) | 0.92 / 0.85 (0.78×) | 48.9% |
| `E8+10` | 0.83 / 0.78 (**0.65×**) | 1.01 / 0.92 (0.93×) | 1.00 / 0.86 (0.86×) | 0.63 / 0.55 (**0.35×**) | 0.99 / 0.91 (0.89×) | 0.95 / 0.85 (0.81×) | 52.8% |
| `E12` | 0.97 / 0.96 (0.93×) | 1.02 / 0.95 (0.97×) | 1.02 / 0.91 (0.92×) | 0.81 / 0.72 (**0.59×**) | 1.00 / 0.94 (0.94×) | 0.99 / 0.90 (0.89×) | 35.1% |
| `E14` | 0.96 / 0.95 (0.92×) | 1.01 / 0.95 (0.96×) | 1.01 / 0.91 (0.92×) | 0.76 / 0.73 (**0.55×**) | 0.98 / 0.93 (0.91×) | 0.95 / 0.88 (0.84×) | 29.3% |
| `V5+7` | 0.74 / 0.74 (**0.55×**) | 1.20 / 1.00 (1.19×) | 1.37 / 0.99 (1.35×) | 0.58 / 0.57 (**0.33×**) | 1.22 / 0.99 (1.22×) | 1.38 / 0.98 (1.36×) | 38.3% |
| `V9+11` | 0.64 / 0.67 (**0.43×**) | 1.18 / 1.00 (1.17×) | 1.35 / 0.99 (1.33×) | 0.55 / 0.52 (**0.29×**) | 1.22 / 1.00 (1.22×) | 1.40 / 0.99 (1.39×) | 47.5% |
| `V13` | 0.63 / 0.74 (**0.46×**) | 1.08 / 1.00 (1.08×) | 1.26 / 1.00 (1.26×) | -- / 0.93 | 1.14 / 1.00 (1.14×) | 1.39 / 1.00 (1.40×) | 20.0% |

- In uncapped runs, high-dimensional orthogonal updates preserve prior mid/tail signals nearly losslessly in additive superposition (bilinear retention 0.89–1.22× after 18 tasks, and still 0.78–1.40× after 38 tasks). Under `cap12`, once a writable slot sits on the cap sphere, every orthogonal subsequent update pushes `‖w + δ‖ > R` and radial rescaling multiplies the existing signal by `R / ‖w + δ‖ < 1`, iteratively contracting early tasks' mid/tail bilinear outputs to **0.43–0.65× (mid)** and **0.29–0.41× (tail)** on the saturated tables. Splitting `cap12` `e0` `slot_up` slots confirms the link directly: slots pinned at the cap at 100k retain **0.649** (mid) / **0.548** (tail) vs **0.870** (mid) / **0.710** (tail) for writable slots below the cap (against **0.978 / 0.949** uncapped).

**Reading.**
1. **Capacity scales past K = 40 without acquisition saturation**, even at 46–49% table lock (`ω_40 = 0.339`). Sequential forgetting at K = 40 (57.9% vs 85.1% diagonal, −27.2) splits into two distinct mechanisms: (a) **same-scene and same-arena visual-action collisions**, where just 11.7% of task pairs (91/780) account for **56.5%** of all forgetting (`libero_90` tasks without a later same-scene writer still hold **80.3%** at K = 40, and cross-suite `libero_90 ← libero_ext` pairs average **+0.19/pair**), and (b) **cumulative background drift** (−0.67/pair across the other 689 pairs) that steadily erodes older two-step tasks over 20–39 subsequent updates.
2. **Per-slot radial norm capping (`cap12`) is ruled out as a sequential-retention lever — slot/table normalisation branch parked (15 Dec 26):** it helps unprotected pretraining tasks (+6.1 pts, `p = 0.0010`) by halving random-walk norm inflation against the frozen backbone, without hurting new-task acquisition (83.3% vs 84.2%, `p = 0.38`), but harms sequential retention (−7.8 pts, `p = 4.4e-12`, especially two-step tasks −11.1 pts) once writable slots saturate the cap sphere (~row 13) because radial rescaling shrinks earlier tasks' orthogonally superposed mid/tail signals (0.29–0.65× vs 0.89–1.22× uncapped, which hold even out to K = 40). Weight-norm capping / slot normalisation is parked; if either failure mode needs revisiting later, the non-destructive levers are read-time selective engagement (plan item 5) for pretraining retention and incoming write-step attenuation on shared `0 < u < 1` slots (`protect_mode=grad_scale` paired with `protect_hard_u=1.0`) for cumulative background drift.

## Entry 10 - 15 Dec 26 (router warm-up probes for same-scene collisions: VLM sentence-anchor mixing and trainable expert anchor projection)

**Why.** In Entry 9 (`seq40`), 56.5% of all 40-task forgetting came from the 11.7% of task pairs sharing the exact same scene or `libero_90` arena. Scoring `cell_s2_mix_s0`'s frozen router across the 40 `seq40` tasks (`scripts/vla_analysis/probe_collision_routing.py`) confirms that pairwise weighted read IoU spikes 4–15× above the cross-arena background (`0.0412`: VLM `0.0378`, expert `0.0441`) on `libero_90` same-scene pairs (`0.1988`: VLM `0.2134`, expert `0.1867`; e.g., `e16..e17` `0.600/0.587`, `e8..e31` `0.328/0.305`, `e8..e28` `0.249/0.187`, `e30..e36` `0.219/0.209`, `e6..e34` `0.144/0.222`, `e12..e26` `0.153/0.219`). Tracing the router code identified two structural causes:
1. On SmolVLA (`n_state = 1`), all ~14 VLM instruction tokens route purely per-token while only the single state token uses the sentence summary, so shared words (`"put"`, `"the"`, `"black"`, `"bowl"`) in the same visual scene alias onto the same VLM slots (~85% of VLM reads), and the sentence summary itself is an unweighted bag-of-words mean.
2. In `_apply_train_memory_only`, the expert anchor projection (`.mlp.anchor_proj`, `960 → 720`) was excluded from `is_router`, leaving `W_a` frozen at random Gaussian initialization throughout router warm-up.

**Design — two parallel router warm-up + 60-task held-out routing audit arms from `smolvla_mix_s0_base/stage1/050000` (all other settings identical to `cell_s2_mix_s0.sh`):**
- **Arm 1 — VLM instruction-token sentence-summary mixing + learned attention summary (`wu_mix_s0_vlm_sentmix`, `configs/wu_mix_s0_vlm_sentmix.sh`):**
  - `--policy.memory_layer.vlm_instr_anchor_weight=0.5`: mixes the RMS-normalized instruction sentence summary `s_instr` into every VLM instruction token's routing lookup key (`rms_nrm(0.5 · rms_nrm(s_instr) + 0.5 · rms_nrm(token_t)) · target`), leaving the live value inputs unmixed.
  - `--policy.memory_layer.instr_attn_pool=true`: replaces the uniform instruction token mean in both VLM and expert anchors with a zero-initialized learned attention scorer (`Linear(D, 1, bias=False)` → masked softmax over valid instruction tokens; bitwise equal to uniform mean at step 0), trained during `warmup` and frozen under `freeze_memory_router`.
- **Arm 2 — Trainable expert anchor projection (`wu_mix_s0_train_ancproj`, `configs/wu_mix_s0_train_ancproj.sh`):**
  - `--policy.memory_layer.train_anchor_proj=true`: single-change arm adding `.mlp.anchor_proj.` to `is_router` so `W_a` trains during the 10,000-step router warm-up on `libero_mix_s0_pre` and freezes downstream.
- **Instrument:** `warmup` (10,000 steps on `libero_mix_s0_pre`) → `audit` (all 60 held-out sequential tasks of `libero_mix_s0_seq`, 400 steps/task at value LR `1e-12`), scored against `cell_s2_mix_s0/audit` with `probe_collision_routing.py` (per-site `core50`/`effnum` and same-scene / same-arena / colliding-pair `wIoU`).

### Entry 10 results (16 Dec 26): sentence-anchor mixing and trainable expert anchor projection

Both 60-task held-out audits completed cleanly and were scored over the 40 `seq40` tasks (`780` pairs) against `cell_s2_mix_s0/audit` (`probe_collision_routing.py`; tables below include the two overnight follow-up warm-up probes described in the addendum).

- **Non-permutation same-scene and same-arena overlap drops sharply on the targeted tower in each arm:**
  - `wu_mix_s0_vlm_sentmix` cuts `libero_90` same-scene VLM `wIoU` (excluding word-order permutation `e16..e17`) from `0.178` to `0.091` (`e12..e26` `0.153 → 0.026`, `e8..e28` `0.249 → 0.025`, `e19..e28` `0.189 → 0.044`, `e30..e36` `0.219 → 0.064`) and same-arena VLM `wIoU` from `0.0622` to `0.0216`.
  - `wu_mix_s0_train_ancproj` cuts `libero_90` same-scene expert `wIoU` (excluding `e16..e17`) by 3.5× from `0.150` to `0.043` (`e8..e28` `0.186 → 0.012`, `e19..e28` `0.176 → 0.029`, `e12..e26` `0.219 → 0.042`, `e14..e26` `0.195 → 0.041`, `e30..e36` `0.208 → 0.066`) and same-arena expert `wIoU` by 5.8× from `0.0520` to `0.0089`, while leaving VLM routing unchanged (`V5..V13` `core50` `629–1236`).
- **Two failure modes exposed in both arms:**
  1. **Intra-task footprint collapse (`core50` compression):** under unweighted mean inter-task separation (`margin = 0`) and same-task query pull (`SupCon` with `contrastive_negatives_only = false`), adding a strong task-constant sentence term causes `query_proj` to suppress time-varying token/state variance. In `wu_mix_s0_vlm_sentmix`, VLM `mean core50` drops 5.5× to `114–215` (`min 55–84`, `min effnum 166–235`) and shallow expert `E4..E8` drops to `245–374`. In `wu_mix_s0_train_ancproj`, expert `mean core50` drops 6–9.5× to `99–145` (`min 83–96`, `min effnum 236–280`, below both the `core50 ≥ 400` and `min effnum ≥ 300` expert audit thresholds).
  2. **Word-order permutation collision (`e16..e17`) worsens:** because both pooling paths remain position-symmetric over post-vision VLM layer-4/5 language tokens, `e16..e17` (`LIVING_ROOM_SCENE4` mirror bowls, identical word multiset) increases from `0.598 / 0.585` (`VLM / Exp`) to `0.700 / 0.658` in `wu_mix_s0_vlm_sentmix` and `0.598 / 0.761` in `wu_mix_s0_train_ancproj`.

### Entry 10 addendum (16 Dec 26): overnight router warm-up probes (`wu_mix_s0_marginlp_w35` and `wu_mix_s0_bochner_pq`)

To test whether the two failure modes above come from (a) unhinged mean separation + positive-pair contrastive pull on additive sentence-mixed queries vs (b) lack of pre-vision positional binding and factorized task/state addressing, two additional 10,000-step `warmup` + 60-task `audit` arms were run from `smolvla_mix_s0_base/stage1/050000`:

1. **`wu_mix_s0_marginlp_w35` (`configs/wu_mix_s0_marginlp_w35.sh`):** combines both Entry 10 query paths at mix weight `0.35` (`vlm_instr_anchor_weight=0.35`, `expert_anchor_weight=0.35`, `instr_attn_pool=true`, `train_anchor_proj=true`), switches `SupCon` to `contrastive_negatives_only=true`, and replaces unweighted mean inter-task separation with a per-task margin-hinged $L_2$ violation norm (`routing_separation_margin=0.05`, `routing_separation_power=2.0`, penalizing `‖relu(sim − 0.05)‖₂` per task so already-separated background pairs exert zero gradient).
2. **`wu_mix_s0_bochner_pq` (`configs/wu_mix_s0_bochner_pq.sh`):** factorizes Product-Key routing (`pq_bochner_rff=true`) across the two subkey halves instead of additively mixing sentence and state features:
   - **Half 1 (`q₁, K₁`, 256 subkeys/head):** routes on pre-vision `embed_language_tokens(lang_tokens)` centered by the vocabulary mean `embed_tokens.weight.mean(0)`, position-bound via per-token circular shift `roll(u_t, 37 · t)` (summed over valid instruction tokens without pre-RFF RMS normalization so shared template tokens cancel identically in `V_A − V_B` and within-task visual frame drift is zero), projected through fixed CPU-seeded Bochner Random Fourier Features (`pq_bochner_gamma=1.4`, `pq_bochner_seed=17`), and regularized during warm-up (`pq_bochner_inv_tau=8.0`, `pq_bochner_margin=0.03`, `vlm_pq_s1_row_band=[6,10]`, `pq_s1_row_band=[3,6]`, `routing_inter_task_separation_weight=4.0`, `routing_intra_task_locality_weight=2.0`, `routing_global_balance_weight=2.0`, `contrastive_loss_weight=0.0`).
   - **Half 2 (`q₂, K₂`, 256 subkeys/head):** routes strictly on unmixed layer-local token/state features (`vlm_router_pool=state`, `expert_anchor_pool=""`), regularized only for column balance and sharpness (`pq_s2_ratio=0.3375` expert, `vlm_pq_s2_ratio=1.5`).

**1. Per-site capacity across the 40 `seq40` tasks (`mean core50 (min)` / `min effnum`, bank = `65,536`; `probe_collision_routing.py`):**

| Site | `cell_s2_mix_s0` (ref) | `wu_mix_s0_vlm_sentmix` | `wu_mix_s0_train_ancproj` | `wu_mix_s0_marginlp_w35` | `wu_mix_s0_bochner_pq` |
|---|---|---|---|---|---|
| `V5` | 630 (175) / 457 | 114 (55) / 166 | 629 (171) / 450 | 182 (80) / 236 | **345 (153) / 388** |
| `V7` | 702 (177) / 488 | 136 (61) / 182 | 702 (182) / 498 | 218 (102) / 293 | **353 (155) / 401** |
| `V9` | 806 (253) / 666 | 157 (62) / 183 | 812 (253) / 658 | 245 (95) / 269 | **350 (153) / 401** |
| `V11` | 977 (334) / 831 | 175 (80) / 232 | 973 (330) / 835 | 292 (83) / 246 | **346 (153) / 405** |
| `V13` | 1235 (475) / 1030 | 215 (84) / 235 | 1236 (473) / 1042 | 356 (97) / 289 | **347 (147) / 383** |
| `E4` | 590 (149) / 443 | 245 (119) / 349 | 99 (83) / 236 | 211 (123) / 362 | **1182 (421) / 1147** |
| `E6` | 675 (164) / 482 | 259 (119) / 358 | 110 (88) / 252 | 240 (141) / 414 | **1089 (325) / 917** |
| `E8` | 876 (279) / 720 | 374 (139) / 414 | 122 (85) / 247 | 275 (140) / 419 | **680 (264) / 748** |
| `E10` | 905 (261) / 710 | 409 (122) / 365 | 125 (92) / 268 | 264 (143) / 427 | **692 (253) / 718** |
| `E12` | 1286 (235) / 635 | 462 (141) / 421 | 134 (92) / 271 | 246 (121) / 362 | **643 (241) / 657** |
| `E14` | 1376 (337) / 870 | 686 (180) / 496 | 145 (96) / 280 | 236 (121) / 356 | **619 (213) / 593** |

**2. Pairwise weighted read IoU (`VLM / Exp / All`) by scene bucket and top `seq40` colliding pairs (`780` pairs):**

| Bucket / Pair | n | `cell_s2_mix_s0` (ref) | `wu_mix_s0_vlm_sentmix` | `wu_mix_s0_train_ancproj` | `wu_mix_s0_marginlp_w35` | `wu_mix_s0_bochner_pq` |
|---|---|---|---|---|---|---|
| All 780 pairs | 780 | 0.0427 / 0.0470 / 0.0450 | 0.0115 / 0.0228 / 0.0177 | 0.0427 / 0.0069 / 0.0232 | 0.0162 / 0.0132 / 0.0146 | **0.0068 / 0.0190 / 0.0135** |
| Exact same scene (`libero_90`) | 12 | 0.2131 / 0.1863 / 0.1985 | 0.1416 / 0.1490 / 0.1456 | 0.2136 / 0.1023 / 0.1529 | 0.1572 / 0.1083 / 0.1305 | **0.0125 / 0.0235 / 0.0185** |
| Exact same scene (`libero_ext`) | 3 | 0.0283 / 0.0662 / 0.0490 | 0.0061 / 0.0237 / 0.0157 | 0.0283 / 0.0049 / 0.0155 | 0.0108 / 0.0158 / 0.0135 | **0.0046 / 0.0226 / 0.0144** |
| Diff scene, same `l90` arena | 76 | 0.0622 / 0.0520 / 0.0567 | 0.0216 / 0.0323 / 0.0274 | 0.0624 / 0.0089 / 0.0332 | 0.0251 / 0.0137 / 0.0189 | **0.0072 / 0.0164 / 0.0123** |
| Non-same-arena background | 689 | 0.0376 / 0.0439 / 0.0411 | 0.0081 / 0.0196 / 0.0144 | 0.0376 / 0.0050 / 0.0198 | 0.0128 / 0.0114 / 0.0121 | **0.0066 / 0.0192 / 0.0135** |
| `e16..e17` (`LR_SCENE4` mirror bowls, −94) | 1 | 0.5976 / 0.5849 / 0.5907 | 0.7004 / 0.6584 / 0.6775 | 0.5977 / 0.7605 / 0.6865 | 0.6810 / 0.7163 / 0.7003 | **0.0288 / 0.0380 / 0.0338** |
| `e06..e34` (`KITCHEN_SCENE2` bowls, −67) | 1 | 0.1437 / 0.2209 / 0.1858 | 0.0886 / 0.1689 / 0.1324 | 0.1438 / 0.1037 / 0.1219 | 0.0259 / 0.0095 / 0.0169 | **0.0083 / 0.0248 / 0.0173** |
| `e30..e36` (`STUDY_SCENE4` books, −67) | 1 | 0.2190 / 0.2081 / 0.2130 | 0.0642 / 0.0661 / 0.0653 | 0.2196 / 0.0660 / 0.1358 | 0.1030 / 0.0694 / 0.0847 | **0.0176 / 0.0218 / 0.0199** |
| `e12..e26` (`KITCHEN_SCENE1/10` drawer, −58) | 1 | 0.1530 / 0.2187 / 0.1888 | 0.0259 / 0.0932 / 0.0626 | 0.1535 / 0.0418 / 0.0926 | 0.0250 / 0.0079 / 0.0157 | **0.0152 / 0.0284 / 0.0224** |
| `e19..e28` (`LR_SCENE5/6` mugs, −43) | 1 | 0.1894 / 0.1758 / 0.1820 | 0.0443 / 0.0997 / 0.0745 | 0.1908 / 0.0288 / 0.1025 | 0.0366 / 0.0210 / 0.0281 | **0.0125 / 0.0231 / 0.0183** |
| `e28..e31` (`LR_SCENE6/5` mugs, −36) | 1 | 0.1507 / 0.1332 / 0.1412 | 0.0170 / 0.0313 / 0.0248 | 0.1522 / 0.0055 / 0.0722 | 0.0105 / 0.0055 / 0.0078 | **0.0057 / 0.0032 / 0.0043** |
| `e08..e28` (`LR_SCENE6` red/white mug, −31) | 1 | 0.2485 / 0.1864 / 0.2147 | 0.0250 / 0.0408 / 0.0336 | 0.2495 / 0.0122 / 0.1201 | 0.0119 / 0.0065 / 0.0090 | **0.0250 / 0.0386 / 0.0324** |
| `e08..e31` (`LR_SCENE6/5` red mug, −29) | 1 | 0.3269 / 0.3032 / 0.3140 | 0.3851 / 0.3135 / 0.3460 | 0.3275 / 0.1333 / 0.2216 | 0.4473 / 0.2255 / 0.3263 | **0.0258 / 0.0278 / 0.0269** |
| `e14..e26` (`KITCHEN_SCENE10` top, −27) | 1 | 0.1430 / 0.1950 / 0.1714 | 0.0416 / 0.1032 / 0.0752 | 0.1438 / 0.0412 / 0.0879 | 0.0505 / 0.0386 / 0.0440 | **0.0093 / 0.0238 / 0.0172** |
| `e08..e19` (`LR_SCENE6/5` mugs, −25) | 1 | 0.1440 / 0.1047 / 0.1226 | 0.0260 / 0.0428 / 0.0352 | 0.1459 / 0.0173 / 0.0758 | 0.0175 / 0.0175 / 0.0175 | **0.0146 / 0.0279 / 0.0219** |
| `e11..e37` (`KITCHEN_SCENE4` drawer, −25) | 1 | 0.2036 / 0.1052 / 0.1499 | 0.2499 / 0.1531 / 0.1971 | 0.2040 / 0.0404 / 0.1148 | 0.3150 / 0.1109 / 0.2037 | **0.0102 / 0.0333 / 0.0228** |

**3. Simulated 60-task hard-veto (`u = 1`) shared-table lock and writable read share `ω` across all 60 `libero_mix_s0_seq` tasks:**

| Arm | Lock at K = 40 (`VLM / Exp`) | Lock at K = 60 (`VLM / Exp`) | `ω_18` (`e17` after `e16`) | `ω_40` | `ω_60` | `min_{1..60} ω_k` |
|---|---|---|---|---|---|---|
| `cell_s2_mix_s0` (ref) | 46.8% / 50.4% | 56.1% / 60.4% | 0.380 | 0.340 | 0.276 | 0.208 |
| `wu_mix_s0_vlm_sentmix` | 13.2% / 27.4% | 18.5% / 35.3% | 0.460 | 0.666 | 0.624 | 0.460 |
| `wu_mix_s0_train_ancproj` | 46.8% / 9.8% | 56.1% / 13.7% | 0.431 | 0.568 | 0.563 | 0.374 |
| `wu_mix_s0_marginlp_w35` | 20.2% / 18.4% | 28.2% / 25.7% | 0.465 | 0.718 | 0.608 | 0.465 |
| `wu_mix_s0_bochner_pq` | **28.2% / 43.2%** | **37.8% / 54.9%** | **0.714** | **0.611** | **0.520** | **0.403** |

- **`wu_mix_s0_marginlp_w35`** recovers `min effnum` above the `150` VLM / `300` expert floors (`236–293` VLM, `356–427` expert) and reduces noun-distinct same-scene collisions across both towers (`e6..e34` `0.017`, `e12..e26` `0.016`, `e8..e28` `0.009`), while expert `mean core50` remains `211–275` (`< 400`) and tasks differing only in word order or a single spatial modifier remain unseparated (`e16..e17` `0.700`, `e8..e31` `0.326`).
- **`wu_mix_s0_bochner_pq`** clears every E62 audit threshold across all 11 sites (`expert mean core50 619–1182 ≥ 400`, `expert min effnum 593–1147 ≥ 300`, `expert bgIoU 0.0190 ≤ 0.10`, `VLM min effnum 383–405 ≥ 150`, `60-task VLM off-diagonal max 0.097 < 0.45`), reduces `libero_90` same-scene `wIoU` by 10.7× (`0.1985 → 0.0185`, matching cross-arena background `0.0135`), separates `e16..e17` (`0.5907 → 0.0338`) and `e8..e31` (`0.3140 → 0.0269`), lifts `e17`'s post-`e16` writable read share `ω_18` from `0.380` to `0.714`, and maintains `ω_60 = 0.520` (`min_{1..60} ω_k = 0.403`) across all 60 tasks. `wu_mix_s0_bochner_pq/aphase` is running on `libero_mix_s0_pre`.

**4. Full 60-task (`1,770`-pair) Half-1 row × Half-2 column factorization (`idx = i₁ · 256 + i₂`):**
- Across all `1,770` pairs of the 60-task sequence (including tasks `41..60`), `cell_s2_mix_s0` has **57 pairs** with all-site `wIoU > 0.10` (`23 > 0.15`, `5 > 0.30`, `2 > 0.50`, 20-pair `libero_90` same-scene mean `0.2332`), including severe single-modifier collisions in tasks `41..60`: `e14..e43` (`KITCHEN_SCENE10` `"butter at the front"` vs `"butter at the back"`, `0.5361`), `e42..e49` (`KITCHEN_SCENE9` `"frying pan under"` vs `"on the cabinet shelf"`, `0.4455`), `e30..e46` (`STUDY_SCENE4` `"book in the middle"` vs `"on the right"`, `0.3033`), `e06..e51` (`0.2350`), and `e52..e53` (`0.2166`).
- In `wu_mix_s0_bochner_pq`, **0 of 1,770 pairs** exceed `0.10` (`max = 0.0974` on `e42..e49`, `p99 = 0.0295`, 20-pair `libero_90` same-scene mean `0.0271`; `e14..e43 → 0.0548`, `e30..e46 → 0.0161`, `e36..e46 → 0.0089`).
- Decomposing each 65,536-slot profile into marginal Half-1 row (`i₁`) and Half-2 column (`i₂`) distributions confirms the intended grid split: each task uses `16.4–18.0 / 256` Half-1 rows on VLM (`201–212 / 256` active across 60 tasks) and `11.2–14.3 / 256` Half-1 rows on expert (`181–186 / 256`), crossed with `98.6–101.7 / 256` VLM columns and `200.8–241.5 / 256` expert state columns (raising global 60-task expert 65k bank `effnum` from `23.5k–31.0k` to `36.8k–45.1k`). On same-scene mirror bowls `e16..e17`, Half-2 state columns reuse the shared scene geometry (`Col wIoU = 0.849` VLM / `0.885` expert) while Half-1 instruction rows separate cleanly (`Row wIoU = 0.063` VLM / `0.042` expert), yielding `0.0288 / 0.0380` 2D slot overlap.

**Reading.**
All three components of `wu_mix_s0_bochner_pq` are load-bearing; dropping any one re-introduces a specific failure mode tested across Entry 10 and the local cached-feature router probes:
1. **Product-Key grid factorization (`Half 1 = instruction rows`, `Half 2 = pure local state/token columns`) prevents `core50` collapse:** additively mixing a static instruction vector and a time-varying state vector into both halves forces a direct tradeoff between task separation and trajectory spread (`core50` drops to `99–275` across `vlm_sentmix`, `train_ancproj`, and `marginlp_w35`), whereas routing both halves on instruction alone would cap an entire episode at single-frame support (`< 100` slots). On a `256 × 256` grid, disjoint Half-1 rows guarantee disjoint `(row, col)` cells even when same-scene tasks share `85–89%` of Half-2 state columns, leaving Half 2 free to preserve full trajectory `core50` (`619–1,182` expert).
2. **Pre-vision unnormalized word sum + multiplicative positional shift (`roll(u_t, 37 · t)`) separates word-order swaps without visual frame drift:** SmolVLM uses RoPE inside attention rather than input positional embeddings, so raw `embed_language_tokens` carries no word order (and even additive `e_t + p_t` encodings commute out under sentence summation: `(e_left + p_3) + (e_right + p_7) = (e_right + p_3) + (e_left + p_7)`). Rotating coordinates multiplicatively by token index before summing breaks commutativity on `e16..e17` while reading pre-vision embeddings eliminates VLM camera-motion frame drift, and leaving the sum unnormalized before RFF ensures every shared word enters with unit weight regardless of prompt length.
3. **Fixed Bochner Random Fourier Features (`cos(γ V Ω + b)`, Rahimi & Recht 2007) cancel arbitrary shared language templates and generalize beyond the 89 pretraining prompts:** for any two prompts `V_A = S + δ_A` and `V_B = S + δ_B` sharing a pair-specific multi-word template `S`, `S` acts as a common phase rotation `ω · S` that cancels identically inside the inner product (`cos(ω · V_A − ω · V_B) = cos(ω · (δ_A − δ_B)) → exp(−½ γ² ‖δ_A − δ_B‖²)`), isolating single-word and word-order differences (`δ_A − δ_B`) without computing pairwise differences at runtime. Because `Ω` (`[960, 512]`, ~1.9 MB) is drawn once from a fixed seed at startup and cached (zero per-pass noise sampling, one `[B, 960] × [960, 512]` multiply per prefix call, `< 0.01%` forward FLOPs), it covers all 960 embedding dimensions isotropically instead of overfitting a learned `W_q` to the ≤88-D span of the 89 pretraining instructions. The deliberate tradeoff is wording sensitivity: Half 1 separates near-identical task instructions cleanly, whereas routing arbitrary paraphrases to identical rows would require a contrastive sentence encoder upstream of RFF.

## Entry 11 - 16 Dec 26 (diagnostic probes on 40-task background drift, VLM write-mask saturation, and pretraining retention)

**Why.** Decompose the two remaining loss terms from `cell_s2_mix_s0_seq40` (Entry 9): (1) cumulative multi-task background drift (`43.5%` of sequential forgetting across `689` non-same-arena pairs, eroding early two-step tasks such as `e2`: `85% → 66% → 15%`), and (2) unprotected pretraining drop (`81.8% stage1 → 50.9% seq20 → 39.5% seq40`).

### 1. Cumulative background drift and VLM write-mask saturation at K = 40

**Closed-loop causal value swaps on pure-drift victim `e2` (`env 2`, `ds 116`, two-step `libero_ext` with zero same-scene writers in `seq40`; `25` episodes × `2` paired seeds `1000, 2000` = `50` episodes/condition, `015000 ↔ 200000`):**
- `before_015k`: **82.0%** (`41/50`) → `after_200k` (after 37 subsequent tasks): **14.0%** (`7/50`).
- **`only_up_restored`** (keeping all 37 later tasks' `slot_down` at `200k`, restoring only `slot_up` on `u_{e2} < 1` from `015k`): **58.0%** (`29/50`, `+26/−4` vs `200k`, `p = 0.0001`), showing that rank-2 output-factor cross-talk (`SiLU(W_down · x_0) · ΔW_up`) drives two-thirds of the 40-task background collapse.
- **`mid_restored`** (`0.25 ≤ u_{e2} < 1` across all tables): **56.0%** (`28/50`, `+23/−2`, `p < 10⁻⁴`) vs **`tail_restored`** (`u_{e2} < 0.25`): **36.0%** (`18/50`, `p = 0.035`); **`expert_restored`**: **52.0%** (`26/50`, `p = 0.0003`) vs **`vlm_restored`**: **30.0%** (`15/50`, `p = 0.057`). Post-hoc zeroing of `u_global < 1` on `200k` scores **6.0%** (`3/50`), confirming `mid` slots carry essential signal and must be protected at write time rather than zeroed at read time.

**VLM write-mask saturation across `K = 0 → 20 → 40` (`bs = 32` effective):**
- `lerobot_sequential_train.py` applies a single `--tfidf_top_t=3072` cap to both towers. While expert (`50` action tokens × `knn = 36`) touches `14,615–25,783` distinct slots per `bs = 32` batch at `K = 0` and `6,563–11,784` unvetoed (`u < 1`) slots at `K = 40` (`0%` saturation), SmolVLA's VLM span (`~14` text+state queries × `knn = 16`) touches only `6,120–9,705` slots at `K = 0`. Once `protect_hard_u = 1.0` locks `43–55%` of VLM tables by `K = 40`, unvetoed batch reads on `V5, V7, V9, V11` fall to **`2,526–2,751 < 3,072`** (`37.1%` of all logged shared-table checks in `seq40` vs `10.9%` in `seq20`), hitting **`100.0%` write-mask saturation** and admitting **`100.0%` of touched `mid` slots** at full `2e-3` AdamW step size (bypassing `read_weight × (1 − u)^4` `corefrac` ranking).
- Tower-proportional write budgets (`exp = 1,536, vlm = 768`, matching the ~2.7× expert/VLM unvetoed batch read ratio) restore `0%` saturation across all 11 sites and equalize `mid`-slot admission (`14.6–23.3%` on `V5..V11`, `13.2–17.4%` on `E4..E10`).

**3-arm adaptation test at K = 41 (`seq40/checkpoints/200000` → Task 41, `env 40`, two-step `libero_ext`, `ω_41 = 0.33`, `1,200` steps at `bs = 8 × 4 = 32`):**

| Arm | VLM / Exp Mask Sat | Core Leak (`u = 1`) | `slot_up` `mid` `Σ‖ΔW‖` | Fresh Mean `‖ΔW‖` | Task 41 Final-100 MSE | Victim MSE Drift (`e10 / e39 / e24` → Mean) |
|---|---|---|---|---|---|---|
| `baseline_t3072` (`exp=3072, vlm=3072`) | 80.0% / 0.0% | `0.00e+00` | `117,157` | `0.067` (1.0×) | `0.1755` (ref) | `+2.97% / +4.72% / +1.09%` → **`+2.93%`** |
| `tower_prop_e1536_v768` (`exp=1536, vlm=768`) | **0.0% / 0.0%** | `0.00e+00` | **`54,319` (−53.6%)** | **`0.123` (1.8×)** | **`0.1834` (+4.5%)** | `+1.11% / +2.40% / +0.28%` → **`+1.26%` (2.3× lower)** |
| `up_atten_t3072` (`3072` + `(1−u)²` step damping on `slot_up`) | 80.0% / 0.0% | `0.00e+00` | `41,830` (−64.3%) | `0.238` (3.6×) | `0.1987` (+13.2%) | `+0.81% / +2.99% / −0.23%` → **`+1.19%` (2.5× lower)** |

### 2. Pretraining retention decomposition and read-time selective engagement (`seq40`, 16 pretraining tasks × 2 paired seeds = 800 episodes)

- **Normalizer-overwrite artifact (`−26.8` pts with memory 100% bypassed):** bypassing all memory layers on `seq40/checkpoints/200000` (bitwise-identical weights to `stage1_050000`) yields only `55.0%` (`56.0%` seed 1000) vs `stage1`'s `81.8%` because `lerobot_sequential_train.py` (`lines 2291–2310`) overwrites `stage1`/`aphase`'s `libero_mix_s0_pre` state/action normalizers with `dataset.meta.stats` of `libero_mix_s0_seq`, shifting `action.mean[z]` by `+2.14 cm` (`−0.0706 → −0.0492`) and `observation.state.std` by `22–25%` under frozen input/output projections.
- **Per-task read-time familiarity (`−15.5` pts of memory interference recovered without union saturation):** while global union `u_global = 1` covers `43–55%` of VLM tables at `K = 40`, each individual task's `corefrac` profile `u_k` covers `~1.0%` (`~630` slots) regardless of `K`. Gating memory per episode with $F_u(x) = \max_{k=1..40} \frac{1}{5}\sum_{\ell \in \{5,7,9,11,13\}} \mathbb{E}_{s \in \text{prefix}}[u_k^{(\ell)}(s)] \ge 0.340$ (zero task ID, zero retraining) engages **`100.00%`** (`600/600`) of single-episode live `LiberoEnv` calls across all `40/40` sequential tasks (`min F_u = 0.346`; boundary task `e38` `92.0%` vs `seq40_b40` `86.0%`) and, paired with `stage1` normalizer preservation, recovers 2-seed (`seeds 1000, 2000`, `800` episodes) pretraining retention from **`39.5% → 81.2%`** (`+41.8` pts, `+350/−16`, `p = 5.0e-83`), indistinguishable from `stage1 = 81.8%` (`−0.5` pts, `+59/−63`, `p = 0.786`; `libero_90` `44.0% → 89.8%` vs `88.2%`; `libero_ext` `35.0% → 72.8%` vs `75.2%`).

**Reading.**
1. **Tower-proportional write budgeting (`exp = 1,536, vlm = 768`)** removes VLM write-mask saturation at high task counts and halves single-task victim drift (`+2.93% → +1.26%`) without the `+13.2%` writer-fit tax and `3.6×` fresh-slot norm concentration of direct `(1 − u)²` step damping (consistent with pi05 `E65 add-20` and Entry 6).
2. **Pretraining retention / read-time selective-engagement branch parked (16 Dec 26):** both the `lerobot_sequential_train.py` normalizer-overwrite cause (`−26.8` pts) and the scale-invariant per-task `max_k E[u_k]` read-time switch (`39.5% → 81.2%` vs `stage1 = 81.8%`) are verified and recorded here, and parked for now so sequential training settings stay apples-to-apples while we focus on scaling task count.

### 3. Within-task Core50 write-and-retract consolidation probe on two-step task `e2`

During standard 5,000-step adaptation (`010000 → 015000`), `e2` (`env 2`, `ds 116`, two-step `libero_ext`) modifies `13,719–28,298` slots per table (`35–43%` of the bank), while only `774–1,354` writable `core50` slots (`1.2–2.1%` of the bank) get hard-locked at the boundary—leaving ~95% of `e2`'s written slots unlocked. Testing a 1,000-step consolidation phase (`bs = 8 × 4 = 32`, `lr: 1.5e-3 → 2e-4`) that smoothly cosine-retracts all non-core rows from `015000` back to `W_start = 010000` over steps `1..500` (`α: 1 → 0`) and polishes `e2`'s writable `core50` `C_{e2}` alone over steps `501..1000` (`0.00e+00` non-core residual; core bilinear norm `‖down‖·‖up‖` scaling up `1.27×–1.48×`), evaluated over 50 paired episodes (`25` × seeds `1000, 2000`):

| Condition (`env 2`, 50 paired episodes) | Seed 1000 / 2000 | Total | vs `after_200k` (`14.0%`, McNemar p) | vs `before_015k` (`82.0%`, McNemar p) |
|---|---|---|---|---|
| `before_015k` (standard broad fit) | 23/25 / 18/25 | **41/50 (82.0%)** | +37/−3 (`< 1e-4`) | -- |
| `after_200k` (standard `seq40` after 37 later tasks) | 4/25 / 3/25 | **7/50 (14.0%)** | -- | +3/−37 (`< 1e-4`) |
| `posthoc_retract_no_consol` (`015k` core + `010k` non-core, no consol) | 0/25 / 0/25 | **0/50 (0.0%)** | +0/−7 (`0.016`) | +0/−41 (`< 1e-4`) |
| `consol_core50_acq` (consolidated `core50` + `010k` non-core) | 18/25 / 20/25 | **38/50 (76.0%)** | **+32/−1 (`< 1e-4`)** | **+6/−9 (`0.61`, NS)** |
| `consol_core50_ret_37task_raw` (`e2` consol + full 37-task `seq40` drift) | 6/25 / 11/25 | **17/50 (34.0%)** | **+14/−4 (`0.031`)** | +3/−27 (`< 1e-4`) |
| `consol_core50_ret_seq_w01` (sequence-wide `w ∈ {0, 1}` core consolidation) | 13/25 / 18/25 | **31/50 (62.0%)** | **+26/−2 (`1.6e-6`)** | +7/−17 (`0.064`) |

- Without consolidation, `e2`'s locked `core50` alone scores `0.0%` (`0/50`); write-and-retract consolidation packs the two-step task into `core50` at `76.0%` (`p = 0.61` vs `82.0%`) with zero non-core write, doubles survival even under unmitigated 37-task `seq40` drift (`14.0% → 34.0%`), and lifts 40-task retention 4.4× to **`62.0%`** (`+48.0` pts, `p = 1.6e-6`) under sequence-wide `w ∈ {0, 1}` single-owner writes even before `bochner_pq` routing.

## Entry 12 - 16 Dec 26 (40-task factorial scaling: Bochner Product-Key routing vs within-task Core50 consolidation)

**Why.** Run the two mechanisms from Entries 10 and 11 as separate single-change 40-task branches (`coverage_split_s0.json` tasks 1–40) against `cell_s2_mix_s0_seq40` (Entry 9: `84.7%` diagonal, `72.8%` prior mean at K = 20, `57.9%` prior mean at K = 40) to measure their individual contributions cleanly—Factor 1 targeting the `56.5%` same-scene/arena collision loss and Factor 2 targeting the `43.5%` cumulative multi-write background drift—before combining them.

**Arm 1 — Factorized Bochner Product-Key routing alone (`cell_s2_bochner_pq_seq40`, `configs/cell_s2_bochner_pq_seq40.sh`):**
- Starting checkpoint: `wu_mix_s0_bochner_pq/aphase/checkpoints/010000` (Entry 10 addendum).
- All sequential adaptation settings identical to `cell_s2_mix_s0_seq40`: first 40 tasks of `coverage_split_s0.json`, 5,000 steps/task (`bs = 16 × 2 = 32`, linear value LR `2e-3 → 2e-4`), `--protect_hard_u=1.0`, `--tfidf_top_t=3072`, no core consolidation, in-run loss matrix, 20 in-run rollouts of each just-trained task, and the full 40×40 4-seed retention triangle (`triseed`, 25 episodes × seeds `1000, 2000, 3000, 4000`).

**Arm 2 — Within-task Core50 write-and-retract consolidation alone (`cell_s2_mix_s0_consol_seq40`, `configs/cell_s2_mix_s0_consol_seq40.sh`):**
- Starting checkpoint: `cell_s2_mix_s0/aphase/checkpoints/010000` (exact same frozen router and A-phase weights as `cell_s2_mix_s0_seq20` and `cell_s2_mix_s0_seq40`).
- Identical to `cell_s2_mix_s0_seq40` except enabling within-task write-and-retract consolidation (`--core_consolidation_enable=true --core_consolidation_broad_steps=2000 --core_consolidation_retract_steps=1500`):
  - **Steps `1–2,000` (broad fit + footprint measurement):** standard TF-IDF (`top_t = 3,072`) + hard-veto (`u_prior ≥ 1.0`) training while accumulating the current task's per-slot read counts; at step `2,000`, freeze the task's writable `core50` set `C_k = {u_k ≥ 1} \ {u_prior ≥ 1}` (union across shared-table sites) and clear Adam moments on all non-core rows (`~C_k`).
  - **Steps `2,001–3,500` (`1,500` steps, smooth retraction):** update only `C_k` while cosine-annealing all moved non-core rows back to start-of-task `W_start` (`α: 1 → 0`).
  - **Steps `3,501–5,000` (`1,500` steps, pure-core polish):** update only `C_k` with all non-core rows pinned at `W_start` (`0.00` net non-core write at boundary; boundary lock `u = 1` aligned 1-to-1 with `C_k`, guaranteeing `w ∈ {0, 1}` single-owner writes and zero multi-task random-walk norm growth across all 40 tasks).

**Pre-registered reads (against `cell_s2_mix_s0_seq20` and `cell_s2_mix_s0_seq40`):**
1. **Diagonal acquisition across all 40 tasks** (`seq40` reference: `84.7%` overall, `91.1%` one-step, `79.5%` two-step), checking in particular whether Arm 2 maintains two-step acquisition across all 21 two-step tasks when restricted to `core50` at task boundaries.
2. **Row-20 (`K = 20`) and Row-40 (`K = 40`) 4-seed prior-task retention** (`seq20` `72.8%`, `seq40` `57.9%`), decomposed into:
   - the **91 same-scene + same-arena pairs** (`−599` pair-pts / `56.5%` of `seq40` forgetting, including `e16 ← e17`, `e6 ← e34`, `e30 ← e36`, `e12 ← e26`, and the `LIVING_ROOM_SCENE5/6` mug cluster — primary target of Arm 1), and
   - the **689 non-same-arena background pairs** (`−462` pair-pts / `43.5%` of `seq40` forgetting, early-cohort decay on tasks 1–20, and table norm growth — primary target of Arm 2).

### Entry 12 results (22 Dec 26)

Both 40-task runs (`200,000` steps each) and both full 40×40 4-seed retention triangles (`40` rows × `4` paired seeds `1000..4000` × `25` episodes/cell = `82,000` rollouts per arm) completed cleanly (`outputs/analysis/seq40_bochner_pq/reports/`, `outputs/analysis/seq40_consol/reports/`).

#### 1. Read 1 — Diagonal acquisition across all 40 tasks (4 paired seeds, 4,000 episodes/arm)

| Slice | n | `seq40` (Entry 9 ref) | `bochner_pq_seq40` (Arm 1) | `consol_seq40` (Arm 2) | `bochner − seq40` (McNemar p) | `consol − seq40` (McNemar p) |
|---|---|---|---|---|---|---|
| All tasks (`1..40`) | 40 | **84.7%** (in-run 83.4%) | **81.6%** (in-run 79.6%) | **80.3%** (in-run 79.2%) | −3.1 (+332/−456, `1.1e-5`) | −4.4 (+340/−515, `2.4e-9`) |
| Tasks `1..20` / `21..40` / `31..40` | 20 / 20 / 10 | 84.2 / 85.2 / 88.3% | 79.8 / 83.5 / **88.8%** | 79.7 / 81.0 / 85.7% | -- | -- |
| One-step (raw BDDL) | 19 | 91.1% | 88.5% | 89.1% | −2.6 | −2.0 |
| Two-step (raw BDDL, all 40) | 21 | **79.0%** | **75.4%** | **72.4%** | −3.6 (+228/−303, `0.0013`) | −6.7 (+218/−356, `9.2e-9`) |
| `libero_90` / `libero_ext` (all 40) | 21 / 19 | 92.8% / 75.8% | 88.8% / 73.7% | 88.4% / 71.5% | -- | -- |
| Just-trained MSE (`1..20` → `21..40`, slope/pos) | 40 | `0.0973 → 0.1008` (`+0.00022`) | `0.1167 → 0.1134` (`−0.00005`) | `0.1410 → 0.1460` (`+0.00075`) | -- | -- |
| Locked share `u = 1` at `K = 40` (`VLM / Exp`) | 7 tables | 46.2% / 49.2% | **30.7% / 42.5%** | 46.2% / 49.2% | -- | -- |
| Writable core share `ω_20` → `ω_40` (`ω_18`) | -- | `0.575 → 0.339` (`0.382`) | **`0.721 → 0.593`** (`0.702`) | `0.575 → 0.339` (`0.382`) | -- | -- |

- **No acquisition saturation through `K = 40` in either arm:** the final decade (`31..40`) acquires at **`88.8%`** in `bochner_pq` and **`85.7%`** in `consol` (vs `88.3%` in `seq40`), with `bochner_pq` cutting VLM table lock at `K = 40` from `46.2%` to **`30.7%`** (`V13` `20.9%`) and keeping `ω_40 = 0.593` (`min_{1..40} ω_k = 0.555` vs `0.315` in `seq40`).
- **Modest two-step diagonal tax from stricter localization:** restricting Half 1 to instruction rows (`bochner_pq`, mean core size `1.29%` vs `2.18%` in `seq40`) costs `−3.1` pts overall (`−3.6` on two-step), and retracting all non-core writes into `C_k` (`consol`, just-trained MSE `0.144` vs `0.099`) costs `−4.4` pts overall (`−6.7` on two-step, while one-step holds `89.1%` vs `91.1%`). Both arms outgain this initial gap within 18–20 tasks and beat `seq40` by **`+16.6` to `+19.5` points** across all 40 tasks at `K = 40` (`bochner_pq` vs `consol` diagonal difference is `+1.3` pts, `p = 0.10`, NS).

#### 2. Read 2 — Retention trajectory across K = 1..40 and cohort stability

| Row (`K`) | `seq40` prior (drop, seeds) | `bochner_pq` prior (drop, seeds) | `consol` prior (drop, seeds) | `bochner − seq40` (McNemar p) | `consol − seq40` (McNemar p) |
|---|---|---|---|---|---|
| 5 | 88.2% (−0.8, 85.0–91.0) | 83.2% (−2.0, 80.0–86.0) | 86.0% (+2.5, 80.0–91.0) | −5.0 | −2.2 |
| 10 | 87.2% (−2.4, 85.3–88.9) | 83.2% (−2.1, 80.4–85.8) | 86.8% (−0.1, 83.1–90.7) | −4.0 (+81/−117, `0.013`) | −0.4 (+74/−78, `0.81`) |
| 17 | 80.7% (−2.9, 78.2–81.8) | 77.4% (−1.8, 75.2–78.8) | 80.7% (+0.2, 77.5–83.8) | −3.3 (+148/−201, `0.0053`) | 0.0 (+168/−168, `1.00`) |
| 18 (post-`e17`) | 75.6% (−8.6, 73.9–76.5) | **77.3%** (**−2.2**, 76.7–79.1) | 76.1% (−4.7, 75.8–76.5) | +1.6 (+239/−211, `0.20`) | +0.4 (+181/−174, `0.75`) |
| **20** | **72.8%** (−10.8 / −13%, 70.3–75.8) | **76.2%** (**−3.1 / −4%**, 73.1–79.2) | **74.8%** (**−4.4 / −6%**, 72.4–77.1) | **+3.4** (+303/−239, **`0.0068`**) | **+2.1** (+266/−227, `0.087`) |
| 25 | 69.3% (−13.4, 67.5–70.7) | 73.8% (−4.3, 71.7–75.3) | **75.3%** (**−2.5**, 73.5–76.7) | +4.5 (+404/−296, `5.1e-5`) | **+6.0** (+373/−228, **`3.6e-9`**) |
| **30** | **62.9%** (−20.1 / −24%, 62.1–65.0) | **74.7%** (**−4.2 / −5%**, 73.0–76.0) | **75.4%** (**−2.8 / −4%**, 73.5–77.1) | **+11.7** (+606/−266, **`2.8e-31`**) | **+12.5** (+635/−272, **`3.6e-34`**) |
| 35 | 60.5% (−24.1, 59.8–61.1) | 76.6% (−4.1, 76.1–77.4) | 75.6% (−4.4, 74.6–77.4) | +16.2 (+842/−293, `5.8e-62`) | +15.2 (+822/−306, `5.2e-55`) |
| **40 (prior 1..39)** | **57.9%** (**−27.2 / −32%**, 54.5–60.2) | **77.8%** (**−4.0 / −5%**, 76.6–78.7) | **75.2%** (**−5.7 / −7%**, 74.1–76.0) | **+19.8** (+1,077/−303, **`7.9e-102`**) | **+17.2** (+1,007/−335, **`2.5e-78`**) |
| **40 (all 1..40)** | **58.2%** | **77.7%** | **74.8%** | **+19.5** (+1,097/−317, **`9.8e-101`**) | **+16.6** (+1,023/−360, **`8.7e-74`**) |

- **Each single-change lever independently cuts 40-task forgetting by 5–6.8×:** relative drop across the 39 earlier tasks falls from **`−32%` (`−27.2` pts)** in `seq40` to **`−5%` (`−4.0` pts)** in `bochner_pq` and **`−7%` (`−5.7` pts)** in `consol` (`bochner_pq − consol` at `K = 40`: `+2.6` pts on prior tasks, `+570/−468`, `p = 0.0017`). Every seed of both arms (`74.1–78.7%`) clears `seq40`'s best seed (`60.2%`) by `14–18` points.
- **Second-half cohort stabilization (`R20 → R40` on tasks `1..20`):** whereas `seq40`'s first-half cohort (`tasks 1..20`) collapses from `74.0%` at `R20` to `41.9%` at `R40` (**`−32.1` pts** over the second 20 tasks: `1..10` `74.2 → 43.5%`, `11..20` `73.7 → 40.2%`), `bochner_pq` loses only **`−5.2` pts** (`76.8% → 71.6%`: `1..10` `77.4 → 73.2%`, `11..20` `76.3 → 70.0%`) and `consol` loses only **`−4.8` pts** (`75.5% → 70.8%`: `1..10` `81.8 → 74.5%`, `11..20` `69.3 → 67.0%`). On the second-half cohort (`21..39`), `R40 − diag` improves from `−11.3` pts (`seq40`, `86.1 → 74.8%`) to **`+0.3` pts** (`bochner_pq`, `83.9 → 84.3%`) and **`−2.3` pts** (`consol`, `82.1 → 79.8%`).

**Breakdown by suite and task type on earlier tasks (`1..39` at `K = 40`, raw BDDL tags):**

| Group | n | `seq40` (`diag → R40`, Δ, drift) | `bochner_pq` (`diag → R40`, Δ, drift) | `consol` (`diag → R40`, Δ, drift) | `bochner − seq40` R40 (`p`) | `consol − seq40` R40 (`p`) |
|---|---|---|---|---|---|---|
| All earlier | 39 | `85.1 → 57.9%` (−27.2, +120.4%) | `81.8 → 77.8%` (**−4.0**, +31.8%) | `80.9 → 75.2%` (**−5.7**, **+9.5%**) | +19.8 (`7.9e-102`) | +17.2 (`2.5e-78`) |
| One-step | 19 | `91.1 → 71.0%` (−20.1, +134.5%) | `88.5 → 87.1%` (**−1.4**, +36.3%) | `89.1 → 84.4%` (−4.7, +10.5%) | +16.1 (`1.1e-39`) | +13.4 (`1.0e-29`) |
| Two-step | 20 | `79.5 → 45.5%` (−34.0, +107.1%) | `75.5 → 69.0%` (**−6.5**, +27.7%) | `73.0 → 66.3%` (**−6.7**, **+8.6%**) | **+23.5** (`8.9e-64`) | **+20.8** (`3.3e-50`) |
| `libero_90` | 21 | `92.8 → 59.0%` (−33.8, +181.0%) | `88.8 → 83.5%` (**−5.2**, +47.0%) | `88.4 → 79.2%` (−9.2, +14.3%) | **+24.5** (`2.4e-90`) | **+20.2** (`3.9e-62`) |
| — `l90` one-step | 13 | `92.8 → 64.8%` (−27.9, +173.8%) | `89.4 → 88.2%` (**−1.2**, +44.6%) | `90.7 → 83.7%` (−7.0, +14.0%) | +23.4 (`4.4e-52`) | +18.8 (`6.4e-36`) |
| — `l90` two-step | 8 | `92.8 → 49.5%` (−43.2, +192.6%) | `87.8 → 75.9%` (−11.9, +51.0%) | `84.6 → 71.9%` (−12.8, +14.7%) | +26.4 (`7.3e-40`) | +22.4 (`1.2e-27`) |
| `libero_ext` | 18 | `76.2 → 56.7%` (−19.6, +49.8%) | `73.7 → 71.1%` (−2.6, +14.1%) | `72.1 → 70.4%` (**−1.7**, **+4.0%**) | +14.4 (`2.3e-24`) | +13.8 (`8.7e-23`) |
| — `ext` one-step | 6 | `87.3 → 84.3%` (−3.0, +49.3%) | `86.5 → 84.5%` (−2.0, +18.1%) | `85.7 → 86.0%` (**+0.3**, **+3.0%**) | +0.2 (`1.00`) | +1.7 (`0.41`) |
| — `ext` two-step | 12 | `70.7 → 42.8%` (−27.8, +50.1%) | `67.2 → 64.3%` (**−2.9**, +12.1%) | `65.3 → 62.7%` (**−2.7**, **+4.5%**) | **+21.5** (`9.2e-30`) | **+19.8** (`1.1e-25`) |

#### 3. Factor 1 vs Factor 2 double dissociation across the 780 task pairs and checkpoint weight tables

**One-row forgetting across all 780 `(earlier i, later j)` pairs (Entry 9 scene/arena buckets):**

| Pair bucket | n | `seq40` Mean Δ (se) / Sum Δ | `bochner_pq` Mean Δ (se) / Sum Δ | `consol` Mean Δ (se) / Sum Δ |
|---|---|---|---|---|
| Exact same scene (`libero_90`) | 12 | −23.67 (10.34) / **−284** | **−1.42 (0.74) / −17** | −8.75 (6.06) / −105 |
| Exact same scene (`libero_ext`) | 3 | −0.67 (1.67) / −2 | −5.00 (2.00) / −15 | +0.67 (3.76) / +2 |
| Diff scene, same `l90` arena | 76 | −4.12 (1.24) / **−313** | **−0.91 (0.48) / −69** | **−0.76 (0.71) / −58** |
| **Combined collision pairs (Factor 1)** | **91** | **−6.58 (1.82) / −599** | **−1.11 (0.42) / −101** | −1.77 (1.02) / −161 |
| Diff `l90` arena | 122 | −1.24 (0.45) / −151 | +0.11 (0.35) / +13 | +0.83 (0.40) / +101 |
| `l90` victim ← `ext` writer | 207 | +0.19 (0.31) / +39 | −0.18 (0.28) / −37 | −0.63 (0.26) / −131 |
| `ext` victim ← `l90` writer | 192 | −0.74 (0.39) / −143 | +0.16 (0.43) / +30 | −0.44 (0.41) / −84 |
| `ext` victim ← `ext` writer (diff scene) | 168 | −1.23 (0.51) / −207 | −0.37 (0.42) / −62 | +0.31 (0.44) / +52 |
| **All non-same-arena pairs (Factor 2)** | **689** | **−0.67 (0.21) / −462** | **−0.08 (0.19) / −56** | **−0.09 (0.19) / −62** |
| **All 780 pairs** | **780** | **−1.36 (0.29) / −1,061** | **−0.20 (0.18) / −157** | **−0.29 (0.21) / −223** |

1. **Factor 1 (same-scene, same-arena, and word-order collisions) — solved by `bochner_pq`, only partially damped by `consol`:**
   - In **`bochner_pq`**, exact `libero_90` same-scene forgetting drops **16.7×** (`−284 → −17` pair-pts; `wIoU = 0.0135` across all 40 tasks, `0.0068` VLM / `0.0190` expert; `0` slots read by `≥ 30` of 40 tasks on any site; pairwise bleed max `0.037` vs `0.129` in `seq40`, `r(bleed, one-row Δ) = −0.03` vs `−0.54`). Every major discrete collision from Entry 9 is eliminated at the colliding row:
     - `e16 ← e17` (`LIVING_ROOM_SCENE4` mirror bowls, word permutation): `94 → 0` (**−94** in `seq40`) vs **`86 → 81` (−5 in `bochner_pq`, `3.7%` exposed read mass vs `26.8%`)** vs `85 → 13` (**−72** in `consol`).
     - `e30 ← e36` (`STUDY_SCENE4` middle vs left book): `92 → 25` (−67) vs **`100 → 98` (−2)** vs `97 → 76` (**−21**).
     - `e8 ← e31` (`LIVING_ROOM_SCENE6/5` red mug on plate vs right plate): `29 → 0` (−29) vs **`88 → 90` (+2)** vs `95 → 53` (**−42**).
     - Moderate-IoU collisions are eliminated by **both** arms (in `bochner_pq` via disjoint Half-1 rows; in `consol` because restricting the writer to its `~1.5%` `C_k` misses the victim's `mid` band unless `wIoU ≳ 0.20`): `e6 ← e34` (`−67` → **`+1` / `−1`**), `e12 ← e26` (`−58` → **`−4` / `−1`**), `e19 ← e28` (`−43` → **`+4` / `−7`**), `e28 ← e31` (`−36` → **`−6` / `−5`**), `e8 ← e28` (`−31` → **`+1` / `+6`**), `e14 ← e26` (`−27` → **`+1` / `−1`**), `e8 ← e19` (`−25` → **`+6` / `+7`**), `e11 ← e37` (`−25` → **`+1` / `−3`**).
   - Across all 780 pairs in `bochner_pq`, the single largest one-row drop is `−17` pts (`e18 ← e39`, `p = 0.030`), and `libero_90` tasks with a later exact same-scene writer (`n = 10`) retain **`80.6%`** at `K = 40` (vs `88.9%` diag, `−8.3`) against `71.4%` (`−18.0`) in `consol` and `35.6%` (`−58.4`) in `seq40`.

2. **Factor 2 (cumulative multi-task background drift and table norm growth) — eliminated by `consol`, still active in `bochner_pq`:**
   - **Checkpoint weight and displacement audit (`aphase/010000 → seq/010000 → seq/100000 → seq/200000`):**
     - Locked-core displacement (`010000 → 200000`, 38 tasks later) is **`0.00e+00`** across all 7 tables in both arms (`0.00%` core leak).
     - In **`consol`**, every unowned (`u < 1`) row across all 7 tables is **bitwise identical (`0.00e+00` max displacement) to `aphase/010000`** (`36.9–51.6%` of table rows modified at `200k`, every modified row written by **at most one task `w ∈ {0, 1}`**; unowned rows stay at `aphase` joint norm `0.88–0.94` VLM / `1.48–1.89` expert). True net boundary write exposure across earlier tasks `1..39` drops **2.5×** from `28.2%` (`seq40`) to **`11.4%`** (`core 0.0%, mid 7.0%, tail 4.5%`; pairwise net bleed mean `0.0057`, max `0.0314`), and mean MSE loss drift drops **12.7×** from `+120.4%` (`+6.65%/task`) to **`+9.5%`** (`+0.54%/task`, median `+4.7%`).
     - Whole-table `200k` joint slot norms `‖[down, up]‖` and bilinear products `mean(‖down‖ · ‖up‖)` are cut **2.6–5.7×** in `consol` without radial sphere contraction, whereas `bochner_pq` (without consolidation) still modifies `75.5–99.99%` of table rows across 40 tasks and accumulates multi-write random-walk norms on unlocked `u < 1` rows:

       | Table | `aphase` (`jn / prod`) | `seq40` `200k` (`jn / prod`, Entry 9) | `bochner_pq` `200k` (`jn [p95] / prod`, `% moved`) | `consol` `200k` (`jn [p95] / prod`, `% moved`, `unowned disp`) |
       |---|---|---|---|---|
       | `V5+7` | `0.95 / 0.19` | `17.22 [36.1] / 175.5` (94%) | `10.99 [28.1] / 83.1` (86.8%) | **`5.45 [23.2] / 33.0`** (**42.0%**, `0.00e+00`) |
       | `V9+11` | `0.90 / 0.09` | `17.53 [38.0] / 190.7` (95%) | `12.24 [31.5] / 102.1` (89.8%) | **`6.32 [25.4] / 41.5`** (**51.6%**, `0.00e+00`) |
       | `V13` | `0.88 / 0.03` | `8.46 [25.4] / 62.5` (92%) | `8.47 [28.3] / 65.4` (75.5%) | **`3.77 [20.3] / 22.8`** (**37.5%**, `0.00e+00`) |
       | `E4+6` | `1.80 / 1.74` | `~9.8 [15.5] / ~58` (95%) | `7.53 [11.3] / 30.8` (99.7%) | **`3.98 [9.2] / 11.7`** (**41.6%**, `0.00e+00`) |
       | `E8+10` | `1.99 / 2.10` | `11.67 [18.2] / 77.2` (96%) | `9.44 [13.6] / 47.1` (100.0%) | **`4.47 [9.3] / 13.6`** (**49.1%**, `0.00e+00`) |
       | `E12` | `1.59 / 1.38` | `~9.2 [15.1] / ~48` (94%) | `8.94 [14.1] / 44.3` (99.3%) | **`3.47 [8.8] / 9.7`** (**36.9%**, `0.00e+00`) |
       | `E14` | `1.59 / 1.39` | `8.62 [14.4] / 43.1` (93%) | `8.16 [13.5] / 38.4` (99.3%) | **`3.32 [8.4] / 8.8`** (**37.7%**, `0.00e+00`) |

   - **Trajectories on early pure-drift victims (`diag → R18 → R20 → R30 → R40`):**
     - `e0` (pos 1, 2-step `libero_ext`, 39 subsequent tasks): `seq40` `79 → 82 → 68 → 54 → 41%` (−38); `bochner_pq` `79 → 52 → 44 → 42 → 31%` (**−48**); **`consol` `75 → 79 → 81 → 74 → 82%` (+7)**.
     - `e1` (pos 2, 1-step `libero_90`, 38 subsequent tasks): `seq40` `94 → 82 → 77 → 75 → 52%` (−42); `bochner_pq` `95 → 93 → 87 → 75 → 70%` (**−25**); **`consol` `91 → 93 → 91 → 88 → 86%` (−5)**.
     - `e2` (pos 3, 2-step `libero_ext` Entry 11 probe task): `seq40` `85 → 60 → 66 → 36 → 15%` (−70); `bochner_pq` `69 → 72 → 76 → 73 → 82%` (+13); **`consol` `72 → 70 → 75 → 71 → 73%` (+1)**.
     - `e5` (pos 6, `libero_90`): `seq40` `91 → 64%` (−27); `bochner_pq` `91 → 77%` (**−14**); **`consol` `92 → 92%` (0)**.
     - `e13` (pos 14, 2-step `libero_90`): `seq40` `76 → 62 → 18 → 1%` (−75); `bochner_pq` `57 → 48 → 38 → 27%` (**−30**); **`consol` `58 → 55 → 56 → 46%` (−12)**.
     - `e18` (pos 19, 1-step `libero_ext`): `seq40` `70 → 69 → 45 → 46%` (−24); `bochner_pq` `70 → 66 → 55 → 50%` (**−20**); **`consol` `67 → 66 → 64 → 66%` (−1)**.
     - `e16` (pos 17, 2-step `libero_90` mirror bowls) displays **both mechanisms sequentially**: `bochner_pq` prevents the `e17` collision at `R18/R20` (`86 → 81 → 81%`, −5) but then loses `−37` points over rows `21..40` (`81 → 56 → 44%`) to unlocked `mid/tail` background drift, whereas `consol` suffers the unfactorized-router collision at `R18` (`85 → 13%`, −72) and then holds **`13% → 17% → 11% → 15%` (`+2` over the next 22 tasks)** with zero subsequent drift. Across all 26 earlier tasks without a later exact same-scene writer, `consol` retains **`77.3%` vs `78.4%` diagonal (`−1.0` pt / `−1%` rel across 40 tasks)**.

**Reading.**
1. **Clean mechanistic double dissociation at 40-task scale:** `cell_s2_bochner_pq_seq40` (`77.8%` prior mean at `K = 40`, `+19.8` pts over `seq40`, `−4.0` vs diagonal) and `cell_s2_mix_s0_consol_seq40` (`75.2%` prior mean at `K = 40`, `+17.2` pts over `seq40`, `−5.7` vs diagonal) each eliminate their targeted failure mode independently. Whereas `25 / 39` earlier tasks lose `≥ 15` points by `K = 40` in `seq40`, `bochner_pq` leaves **5** such tasks (`e0 −48`, `e1 −25`, `e13 −30`, `e16 −42` [`−5` at R20, `−37` post-R20], `e18 −20`)—all five driven by cumulative multi-write drift on unlocked `u < 1` rows and held to `+7, −5, −12, +2 (post-R18), −1` by `consol`—while `consol` leaves **4** such tasks (`e8 −41`, `e16 −70` [`−72` at R18], `e19 −16`, `e30 −18`)—all four driven by high-IoU (`0.21–0.59`) same-scene/arena collisions of the old router and held to `+3, −5 (at R18), −6, +3` by `bochner_pq`.
2. **Orthogonality of the two levers:** per-task `max(R40_bochner, R40_consol)` across the 39 earlier tasks reaches **`81.8%`** (`+0.4` pts vs diagonal), and projecting `consol`'s boundary-only `C_k` writes onto `bochner_pq`'s routing profiles reduces `K = 40` union net write exposure to **`8.15%`** (vs `28.2%` `seq40`, `21.7%` `bochner_pq`, `11.4%` `consol`) and max pairwise net bleed **8.2×** (`0.129 → 0.0157`; `e16 ← e17` `0.129 → 0.0065`). The main observed cost to weigh when combining them is the modest two-step diagonal acquisition tax (`79.0%` `seq40` → `75.4%` `bochner_pq`, `72.4%` `consol`) from concentrating boundary capacity into `~1.3–2.2%` `core50` footprints.

## Entry 13 - 23 Dec 26 (Two-step core-width probe and 60-task combined scaling: Bochner Product-Key routing + within-task core consolidation at `u = 1.0` and `u = 0.70`)

### 1. Pre-flight Probe 8 — Two-step capacity × core-width interaction on `bochner_pq` + `consol`

**Why.** Both single-change 40-task levers paid a modest two-step diagonal acquisition tax (`79.0%` `seq40` → `75.4%` `bochner_pq`, `72.4%` `consol`) because `bochner_pq` concentrates each task's Half-1 query mass onto narrower row bands (`core50` `~350–740` slots on VLM and deep expert `E12/E14`, `~1,150` on `E4+6`) while `consol` restricts boundary writes strictly to `{u_k ≥ τ}`. Because `corefrac` normalizes `u_k = min(1, c / c_{50%})`, lowering `--protect_hard_u` from `1.00` to `τ < 1.00` widens both the consolidated write core and the subsequent hard lock to `{c ≥ τ · c_{50%}}`.

**60-task `wu_mix_s0_bochner_pq` routing-audit table-lock scan (`memory_by_task` across all 60 sequential tasks):**

| `--protect_hard_u` (`τ`) | Per-task read mass covered (VLM / Exp, mean) | Table locked at `K = 40` (VLM / Exp) | Table locked at `K = 60` (VLM / Exp) |
|---|---|---|---|
| `1.00` (default `core50`) | `56.2% / 50.0%` (`~53%`) | `32.1% / 43.2%` | `42.6% / 54.9%` |
| `0.70` (wider core) | `~77% / ~65%` (`~71%`) | `~44% / ~58%` | `~57% / ~70%` |
| `0.50` (wide core) | `~84% / ~75%` (`~80%`) | `~50% / ~68%` | `~63% / ~79%` |

**Local RTX 4090 probe (`outputs/analysis/seq40_bochner_pq/probe8_consol_core_width_2step.json`):** starting from `wu_mix_s0_bochner_pq/aphase/checkpoints/010000` under realistic `K = 20` Bochner PQ prior lock (`u_prior ≥ τ` across the first 19 tasks), an abbreviated schedule (`850` broad steps at `bs = 8 × 4 = 32`, `lr: 2e-3 → 3e-4`, forked into `550` consolidation steps with `275` cosine-retract + `275` pure-core polish, `lr: 1.5e-3 → 2e-4`) was evaluated across the two sharpest two-step pinch tasks (`env 13`, `libero_90` close bottom drawer + open top drawer; `env 2`, `libero_ext` ramekin on storage box + popcorn on shelf; `25` episodes × seeds `1000, 2000` = `50` paired rollouts/task = `100` rollouts/arm; `0.00e+00` non-core drift verified across all consolidated arms):

| Condition (`K = 20` Bochner PQ prior lock) | `env 13` writable core (`V / E4+6..8+10 / E12..14`) | `env 13` MSE / SR (`50` ep) | `env 2` writable core (`V / E4+6..8+10 / E12..14`) | `env 2` MSE / SR (`50` ep) | Pooled 2-step SR (`100` ep) |
|---|---|---|---|---|---|
| `no_consol_broad` (broad control, `~2.6k V / 6.8k E` written) | -- | `0.2930` / **16.0%** | -- | `0.1717` / **36.0%** | **26.0%** |
| `consol_tau100` (`τ = 1.00`, `~53%` reads) | `316–592 / 642–740 / 198–228` | `0.3252` / **6.0%** | `515–870 / 533–700 / 598–627` | `0.1758` / **42.0%** | **24.0%** (`−2.0` vs broad) |
| `consol_tau070` (`τ = 0.70`, `~71%` reads) | `484–744 / 802–916 / 249–323` | `0.3087` / **10.0%** | `678–1046 / 636–666 / 871–874` | `0.1768` / **46.0%** | **28.0%** (`+2.0` vs broad, `+4.0` vs `1.00`) |
| `consol_tau050` (`τ = 0.50`, `~80%` reads) | `563–781 / 891–969 / 320–421` | `0.3086` / **18.0%** | `724–1099 / 518–707 / 1010–1049` | `0.1753` / **40.0%** | **29.0%** (`+3.0` vs broad, `+5.0` vs `1.00`) |

- **Reading:** Combining `bochner_pq` + `consol` at `τ = 1.00` does not cause catastrophic capacity collapse (`24.0%` vs `26.0%` broad control; `42.0%` vs `36.0%` on `env 2`), but on `env 13` deep action-expert layers `E12/E14` pinch to `198–228` writable slots (`MSE 0.293 → 0.325`, `16% → 6%`). Widening to `τ = 0.70` expands pinched VLM and deep-expert cores by `+25–45%` (`249–323` on `env 13` `E12/E14`, `871–874` on `env 2` `E12/E14`), recovers MSE (`0.309`) and lifts pooled rollouts to `28.0%` (`46.0%` on `env 2`), while avoiding the `E4+6` prior-lock crowding that begins at `τ = 0.50` (`700 → 518` writable `E4+6` slots on `env 2`, `79%` expert lock by `K = 60`).

### 2. Full 60-task combined cluster experiment (`coverage_split_s0.json` tasks `1–60`, `300,000` steps/arm)

Because tasks `1–40` of `coverage_split_s0.json` are an exact prefix of all `60` sequential tasks, running all `60` tasks (`300,000` steps = `60 × 5,000` + full 60×60 4-seed `triseed` retention triangle, `25` episodes × seeds `1000, 2000, 3000, 4000` = `45,750` episodes/seed = `183,000` rollouts/arm) yields both the exact zero-confound Row-40 2×2 factorial comparison against Entries 9 & 12 and full 60-task continual scaling in a single pass.

- **Arm 1 — Pure 2×2 combination at default `τ = 1.0` (`cell_s2_bochner_pq_consol_seq60`, `configs/cell_s2_bochner_pq_consol_seq60.sh`):**
  - Starting checkpoint: `wu_mix_s0_bochner_pq/aphase/checkpoints/010000`.
  - All 60 tasks of `coverage_split_s0.json`, 5,000 steps/task (`2,000` broad + `1,500` cosine-retract + `1,500` pure-core polish), `--protect_hard_u=1.0`, `--tfidf_top_t=3072`, `w ∈ {0, 1}` single-owner boundary writes. Zero hyperparameter changes relative to `cell_s2_bochner_pq_seq40` and `cell_s2_mix_s0_consol_seq40`.
- **Arm 2 — Wider `~71%`-read core combination at `τ = 0.70` (`cell_s2_bochner_pq_consol_u070_seq60`, `configs/cell_s2_bochner_pq_consol_u070_seq60.sh`):**
  - Identical to Arm 1 in every setting except `--protect_hard_u=0.70` (consolidates into and locks `{u_k ≥ 0.70}`, preserving `w ∈ {0, 1}` single-owner writes and zero unowned-slot drift while trading `~12–15` pts more table lock at `K = 40/60` for `~30%` larger per-task cores on narrow layers).

**Pre-registered reads:**
1. **Row-40 (`K = 40`) 2×2 factorial completion** against `cell_s2_mix_s0_seq40` (`57.9%` prior mean, `84.7%` diag), `cell_s2_mix_s0_consol_seq40` (`75.2%` prior, `80.3%` diag), and `cell_s2_bochner_pq_seq40` (`77.8%` prior, `81.6%` diag):
   - Whether Arm 1 (`u = 1.0`) simultaneously holds same-scene/word-order pairs near `bochner_pq` (`e16 ← e17`, `e30 ← e36`, `e8 ← e31`) **and** eliminates the post-collision / early-cohort multi-task drift that still cost `bochner_pq` `e0 (−48)`, `e16` post-R20 `(−37)`, `e13 (−30)`, `e1 (−25)`, `e18 (−20)`, pushing `K = 40` prior retention past both single-change arms (`> 78%`).
   - Whether Arm 2 (`u = 0.70`) improves two-step diagonal acquisition over Arm 1 (`u = 1.0`) without paying back prior retention via wider core overlap.
2. **Row-60 (`K = 60`) full-split scaling (`59` prior tasks, `60` diagonal tasks):**
   - Diagonal acquisition across tasks `41–60` (checking late-sequence writable capacity under `43%/55%` vs `57%/70%` table lock), prior-task retention across all `59` earlier tasks at `K = 60`, cohort curves (`1–10`, `11–20`, `21–30`, `31–40`, `41–50`, `51–59`), and `w ∈ {0, 1}` unowned-slot invariance (`0.00e+00` displacement from `aphase/010000`).




