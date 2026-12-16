from dataclasses import dataclass, field
from typing import List


@dataclass
class MemoryLayerConfig:
    """
    Configuration for optional memory layers attached to a policy.

    This controls a lightweight, single-GPU Product-Key-like memory that can be
    attached alongside select MLP layers in an expert transformer.
    """

    # Whether to enable memory layers for the policy
    enabled: bool = False

    # Which expert layers to attach the memory to (indices in expert depth).
    # If empty, no expert layers are wrapped.
    layers: List[int] = field(default_factory=list)

    # Optionally, attach memory to VLM text backbone layers (indices in VLM text depth).
    # If empty, no VLM layers are wrapped.
    vlm_layers: List[int] = field(default_factory=list)

    # Memory architecture parameters (kept simple for single-GPU)
    mem_n_keys: int = 128
    mem_heads: int = 4
    mem_knn: int = 16
    mem_share_values: bool = True  # reserved for parity; not used across modules here
    mem_k_dim: int = 256
    mem_v_dim: int = -1  # -1 -> same as model dim
    swilu_projection: bool = True
    value_fixed_lr: float = 1e-3
    mem_gated: bool = True

    # Optimizer override for memory values (param group)
    memory_lr: float = 1e-3
    memory_weight_decay: float = 0.0

    # Metrics: when true, record per-batch selected slot indices to enable
    # diversity/coverage logging during training (logged via policy.forward).
    log_usage: bool = False

    # When true, accumulate CPU-side usage histograms each step (for offline stats).
    # Not required for TF-IDF gating in sequential training.
    aggregate_usage: bool = False

    # Integration mode: when True, output is memory-only (layer_out = mem(x)).
    # Default False keeps residual addition (layer_out = mlp(x) + mem(x)).
    memory_only: bool = False

    # Language-conditioned query projection: when True, concatenate task embedding
    # to query input before projection, biasing each task toward distinct memory slots.
    lang_to_query: bool = False
    # Sentence-transformers model name for computing task embeddings.
    embedding_model: str = "all-MiniLM-L6-v2"
    # Method for fusing language embeddings into query projection:
    # - "concat": concatenate language embedding to hidden state before projection
    # - "film": apply FiLM modulation (Feature-wise Linear Modulation) after projection
    fuse_method: str = "concat"
    # Depth of the state-path query projection. 1 (default) = the original single
    # linear (byte-identical). >=2 inserts SiLU-separated hidden layers of width
    # query_proj_hidden_dim (0 -> input_dim) before the final projection to
    # heads*k_dim. Motivation: on a FROZEN backbone (train_memory_only staged
    # pretraining) the routing losses cannot separate tasks by co-adapting hidden
    # states; a nonlinear query head restores a learnable routing surface.
    query_proj_layers: int = 1
    query_proj_hidden_dim: int = 0

    # Frozen-base routing (dual-path). When True, memory ROUTING (query projection
    # + gate) reads the backbone features as they would be WITHOUT any memory
    # contribution (a memory-free forward of the frozen expert from the first
    # memory layer onward), while the value/output path still acts on the live
    # residual stream. Motivation (research_log E38): with routing computed from
    # the live stream, sequential value training perturbs the stream and re-points
    # the frozen router above the first memory layer (measured: per-task footprint
    # IoU 0.21-0.33 at L10-14 after 7 blocks vs exactly 1.0 at L8, whose input is
    # immutable) — every earlier task's reads slide off the slots it adapted.
    # Frozen-base routing makes the addressing stationary by construction at every
    # memory layer. Default False = original behavior, byte-identical.
    # E45: the same flag now also governs the VLM tower — with >= 2 VLM memory layers,
    # every VLM layer above the first routes on a frozen (memory-free) prefix stream
    # (compute_frozen_prefix_layer / the inference dual pass), closing the one-layer
    # routing-drift channel L15 -> L16. A single VLM layer needs no fork (its router
    # input is memory-free by placement).
    use_frozen_base_input_features: bool = False

    # E59: FULL memory-free pre-pass — lifts the VLM placement guard, enabling
    # interleaved expert/VLM memory placement (e.g. expert [4,6,8,10,12] with VLM
    # banks at or below expert layers). Requires use_frozen_base_input_features.
    # Implementation: instead of the lazy per-tower forks, one no-grad forward of
    # the WHOLE network with every memory module bypassed computes ALL routing
    # inputs per batch — expert router_x, VLM router_x, the E52 expert anchors
    # (captured during the pre-pass and locked against live-pass overwrite), and
    # at inference the memory-free prefix KV the expert's pass A attends. The
    # stationarity property is identical ("routing reads f_frozen(obs)"), obtained
    # by computation instead of by placement constraint. Cost: ~one extra forward
    # per training step (no backward), ~one extra prefix pass per inference chunk.
    # Default False = byte-identical to the lazy-fork implementation.
    frozen_prepass: bool = False

    # E68 ablation A1 (LIVE addressing). Lifts the interleaved-placement guard WITHOUT the
    # pre-pass and WITHOUT frozen-base routing, so routers, gates and anchors read the live
    # (memory-perturbed) stream — exactly the non-stationarity the guard exists to prevent
    # (E38's routing-drift channel). Ablation-only: never set on a production cell. Must be
    # combined with use_frozen_base_input_features=false and frozen_prepass=false (enforced
    # in __post_init__). Default False = byte-identical.
    allow_nonstationary_routing: bool = False

    # Dropout probability applied to retrieved memory slots during training.
    # When > 0, randomly drops retrieved slots and renormalizes the remaining weights.
    dropout_prob: float = 0.0

    # Query Contrastive Loss: pushes query representations apart across tasks in a
    # batch to encourage task-specific memory slot usage.
    # Weight λ for query contrastive loss; disabled if 0.
    contrastive_loss_weight: float = 0.0
    # Margin for cosine penalty (0 = no margin, hinge-style loss if > 0).
    contrastive_margin: float = 0.0
    # Method for computing the contrastive loss:
    # - "centroid": compute per-task query centroid, penalize pairwise cosine similarity
    #   between centroids (cheap, stable, captures average routing direction)
    # - "sample": supervised contrastive loss (Khosla et al.) on per-sample query vectors,
    #   pulling same-task samples together and pushing cross-task samples apart
    #   (tighter intra-task clusters, tail-overlap reduction, quadratic in batch size)
    contrastive_method: str = "centroid"
    # When True and contrastive_method="sample", the SupCon denominator only
    # sums over cross-task (negative) pairs instead of all non-self pairs.
    # This removes the intra-class uniformity pressure that can cause
    # representation collapse at high contrastive_loss_weight values.
    contrastive_negatives_only: bool = False
    # Optional cross-batch FIFO queue size for sample-wise contrastive.
    # When > 0 and contrastive_method="sample", each layer keeps the latest
    # detached per-sample query vectors and task_ids to increase the pool of
    # negatives/positives without increasing the micro-batch size.
    # 0 preserves the original in-batch-only behavior.
    contrastive_query_queue: int = 0

    # Optional cross-batch FIFO queue (in SAMPLES) of per-token routing queries,
    # used to estimate per-task reference slot-distributions for the inter-task
    # separation loss. Without it, separation only sees the ~B tasks present in
    # the current micro-batch (~1 sample/task when batch_size << num_tasks), so
    # the per-task histograms are noisy and most task pairs are never co-present.
    # When > 0, each step recomputes the queued queries' routing against the
    # CURRENT keys (no grad to the stored queries) to form detached references
    # covering all recently-seen tasks; the current batch is pushed away from
    # them. 0 preserves the original current-batch-only behavior.
    routing_query_queue: int = 0

    # Routing regularizers operate on the joint product-key candidate distribution:
    # 1. Take top-M subkeys in each PQ half (M = routing_loss_topk or mem_knn)
    # 2. Form the M×M Cartesian-product candidate slots (matching retrieval)
    # 3. Softmax over those M² joint candidate scores per sample per head
    # 4. Scatter per-task distributions into the full slot space (n_keys²)
    # 5. Compute locality/separation losses on those full-slot distributions
    #
    # This directly regularizes the slot distribution that retrieval actually
    # uses, rather than the dense PQ-half marginals which can be satisfied by
    # moving tail mass without affecting the retrieved slots.
    #
    # - intra-task locality: keep each task's effective final-slot support in a target range
    # - inter-task separation: penalize overlap between different task slot distributions
    # - global_balance: penalize collapse of the aggregate distribution
    routing_intra_task_locality_weight: float = 0.0
    routing_inter_task_separation_weight: float = 0.0
    # Optional margin m >= 0 and generalized Lp exponent p >= 1 for inter-task separation:
    # penalizes ||relu(sim_i - m)||_p per task instead of the unweighted mean over all pairs,
    # avoiding Cauchy-Schwarz footprint shrinkage on already-disjoint background pairs.
    # Defaults (margin=0.0, power=1.0) preserve the exact legacy unweighted mean.
    routing_separation_margin: float = 0.0
    routing_separation_power: float = 1.0
    # Number of top subkeys per PQ half used to form joint candidates for the
    # routing loss. 0 means use mem_knn (matching retrieval exactly).
    routing_loss_topk: int = 0
    # Effective support bounds for the intra-task locality loss, measured over
    # actual final product-key slot ids (in the n_keys² space) per head.
    # 0 means "use a heuristic default":
    # - min_support -> max(mem_knn, 8)
    # - max_support -> max(8 * mem_knn, candidate_pool // 2)
    routing_intra_task_min_support: int = 0
    routing_intra_task_max_support: int = 0
    # Deprecated aliases preserved for backward compatibility with existing scripts.
    routing_compactness_weight: float = 0.0
    routing_separation_weight: float = 0.0
    routing_global_balance_weight: float = 0.0

    # Value Vector Corruption: adds Gaussian noise to retrieved values during training
    # to build robustness to value drift during sequential adaptation.
    # Per-slot probability of corruption; disabled if 0.
    corruption_prob: float = 0.0
    # Standard deviation of additive Gaussian noise.
    corruption_std: float = 0.1

    # ---- Value-INPUT noise (E57 off-trail lever) ----
    # Perturbs the live hidden state consumed by the LoRA slot transforms during TRAINING
    # only, widening the value content's competence neighborhood around the demo manifold
    # (the E57 off-trail campaign: retrieval is healthy off-manifold, the value function
    # is not). Strictly value-side: the router/gate (frozen-branch under
    # use_frozen_base_input_features), the swilu modulation path, and the plain MLP all
    # see the CLEAN x. Noise = Bernoulli(p) per (row, dim) x N(0,1) x sigma_layer x the
    # current batch's per-dim input std (self-calibrating scale) x an optional per-row
    # amplitude draw. Doses are per-layer, calibrated from the measured off-trail hidden
    # displacement (probe_value_input_calib.py; obs-driven first-denoise-step captures).
    # Per-dim Bernoulli probability; 0 (default) disables the mechanism entirely.
    value_input_noise_p: float = 0.0
    # Per-layer sigma (relative to per-dim input std), matched to `layers` by order for
    # the expert tower. Empty -> 0 everywhere (off). Length must equal len(layers).
    value_input_noise_sigma: List[float] = field(default_factory=list)
    # Same, for the VLM tower — matched to `vlm_layers` by order (threaded into the
    # derived VLM cfg's value_input_noise_sigma at attach time).
    vlm_value_input_noise_sigma: List[float] = field(default_factory=list)
    # Per-row amplitude multiplier drawn uniformly from [lo, hi] each row, covering the
    # near-to-far excursion band (~[0.5, 1.5] per the E57 calibration). [1,1] = fixed.
    value_input_noise_amp: List[float] = field(default_factory=lambda: [1.0, 1.0])

    # Value type: determines what each memory slot stores and how it's used.
    # - "vector": each slot is a value vector (original behavior, weighted sum of vectors)
    # - "lora": each slot is a tiny LoRA (low-rank transform), output is weighted sum of LoRA outputs
    value_type: str = "vector"
    # Rank for LoRA-style slots (only used when value_type="lora").
    # Lower rank = fewer params but less capacity per slot.
    lora_rank: int = 2
    # Optional per-layer LoRA ranks (only used when value_type="lora"). When non-empty,
    # its length must equal the number of attached expert `layers` and it is matched to
    # `layers` by order, overriding the scalar `lora_rank` per layer. Empty -> use the
    # scalar `lora_rank` for every layer (backward compatible).
    layer_ranks: List[int] = field(default_factory=list)

    # ---- VLM-side (prefix / paligemma language-model) memory layers (E44 build) ----
    # When vlm_layers is non-empty, an ADDITIONAL set of memory modules is attached to the
    # listed paligemma language_model layers, with their OWN bank geometry below (the expert
    # fields above keep governing the expert-side modules). The VLM modules attach to the
    # TEXT SPAN only: memory output is added to the last `vlm_text_span` prefix positions
    # (the tokenized language field = instruction + state-as-text in pi05), and retrieval is
    # computed only on that slice — the span carries 36-57% of loss leverage at 20x the
    # per-position density of image tokens, with far more open routing geometry
    # (inter-task cos 0.73-0.86 vs 0.96+; E44 span-attribution + placement probes).
    # Empty list (default) = no VLM memory = byte-identical legacy behavior.
    vlm_layers: List[int] = field(default_factory=list)
    vlm_mem_n_keys: int = 256
    vlm_lora_rank: int = 2
    vlm_mem_knn: int = 16
    vlm_text_span: int = 200  # = pi05 tokenizer_max_length (the whole language field)
    # Pooled routing for the state-as-text sub-span (E45). The language field is two
    # different objects: instruction tokens are task-pure routing keys; state tokens are
    # shared digit vocabulary whose per-token routing sprawls task-generically (the E44
    # sweep failure: state-region famIoU 0.38-0.40 vs instruction 0.21-0.22). Modes:
    #   ""         - legacy per-token routing over the whole span (the swept design)
    #   "anchored" - instruction positions route per-token; every position from the
    #                ", State:" boundary on routes with ONE shared per-sample key
    #                a*rms_nrm(mean instr tokens) + b*rms_nrm(mean state tokens)
    #                (task anchor + smooth state offset; value path stays per-position)
    #   "state"    - as "anchored" but the shared key is rms_nrm(mean state tokens) only
    # Component RMS-normalization corrects the coherence-dependent norm shrinkage of
    # pooled means (a mean of N unit-RMS vectors has norm ~sqrt(rho)).
    vlm_router_pool: str = ""
    vlm_router_pool_weights: List[float] = field(default_factory=lambda: [1.0, 1.0])
    # Route-once for the pooled state sub-span (E46). True (default): the shared key is
    # routed ONCE per sample on a compact sequence and the slot palette is applied to
    # every state position — identical forward output, but the routing/contrastive
    # losses and queues then count the shared key ONCE (deduped). False: the legacy
    # broadcast path — the shared key is routed independently at every state position,
    # so the losses/queues weight it by its served-position count (n_state, ~35x).
    # The E46 audits showed the deduped losses under-weight the palette relative to its
    # deployment read mass and collapse it to ~2 draws (famIoU 0.08 -> 0.19-0.24), so
    # ROUTER WARM-UPS should run False (mass-correct training signal); value-training
    # and inference stages keep True for the VRAM savings — with the router frozen the
    # two paths are numerically interchangeable (parity ~1e-7) and the losses inert.
    vlm_route_once: bool = True
    # IMAGE-SPAN pooled routing (E49/1A). When > 0 (and vlm_router_pool="anchored"),
    # the VLM modules ALSO serve the image block: each ACTIVE camera's 16x16 patch grid
    # is split into vlm_image_regions x vlm_image_regions spatial regions, and every
    # position in a region shares ONE per-sample router key
    #   rms_nrm( a*rms_nrm(mean instr tokens) + b*rms_nrm(mean region patches) )
    # rescaled to the language-field token RMS (keys stay in-distribution for the one
    # query projection serving all key types). Empty-camera slots (img_mask False) are
    # excluded entirely. Per-token image routing is deliberately unsupported: patch-level
    # between/within task variance is 0.06-0.22 (the state-digit sprawl band; E49 probe).
    # Value path stays per-position on the live hidden, as with the state palette.
    # 0 (default) = text-span only, byte-identical legacy behavior. 2 => 4 regions/cam.
    vlm_image_regions: int = 0
    vlm_image_pool_weights: List[float] = field(default_factory=lambda: [1.0, 0.5])
    # Router-only fast path (warm-ups only): skip the per-row slot gather / value math
    # and substitute exact zeros for the pre-projection value output. BITWISE-identical
    # to the real path when all slot_up tensors are at zero init (router warm-ups pin
    # values; lora slot output = up @ silu(down @ x) = 0 exactly) — the projection/gate
    # tail still runs so the value_proj bias term is preserved. Makes the literal
    # broadcast warm-up affordable over the ~560-position image+language span.
    # NEVER set when values are trained (A-phase/sequential) — outputs would be wrong.
    router_only_fast: bool = False
    # EXPERT-ANCHOR pooled routing (E52 — the E45 "state-hidden trick" applied to the
    # expert tower). When "text", every EXPERT memory layer j mixes the pooled LM
    # INSTRUCTION hidden captured at LM layer j (per-layer pairing, Josh's spec:
    # expert_token_i_j receives text_pooled_j) into its ROUTING features:
    #   routing_input_p = B*rms_nrm(W_a @ anchor_j) + (1-B)*rms_nrm(token_p),
    # rescaled to the batch-mean token RMS (both components hard-normalized, so W_a's
    # overall scale cancels and B is exactly the mix ratio; B = expert_anchor_weight).
    # W_a is a per-module learned (expert_dim x expert_anchor_src_dim) map, tagged as a
    # ROUTER param (pk_query_proj_param): trains only in router warm-ups, frozen
    # downstream. Anchor layers sit below min(vlm_layers) by the placement guard, so
    # the anchor is a memory-free (stationary) function of the frozen backbone; it is
    # captured detached. Query + gate read the mixed features; the VALUE path always
    # consumes the live per-position hidden. Rows without a usable instruction span
    # fall back to pure per-token routing. "" (default) = off, byte-identical legacy.
    # Rationale (E52 anchor ledger): expert features are crowded (inter-task cos
    # 0.93-0.98) while the pooled LM instruction hidden is the most open task geometry
    # measured (0.67-0.80, best LOW in the stack); mixing at B=0.5 moves the init
    # key geometry to ~0.81 inter-task cos at a healthy conditionality proxy (0.87).
    expert_anchor_pool: str = ""
    expert_anchor_weight: float = 0.5
    # Source width of the anchor (paligemma LM hidden). Default = gemma_2b.
    expert_anchor_src_dim: int = 2048
    # When True, include `.mlp.anchor_proj` (the E52 expert-anchor projection W_a) in the
    # router parameter set (`is_router`), so it trains during `train_router_only` warm-ups
    # and freezes under `freeze_memory_router`. Default False preserves historical behavior
    # where `anchor_proj` stayed frozen at random initialization.
    train_anchor_proj: bool = False
    # VLM instruction-token sentence-anchor mixing weight in [0, 1]. When > 0 (requires
    # `vlm_router_pool="anchored"`), VLM instruction positions [ih, il) mix the RMS-normalized
    # instruction sentence summary into their routing lookup key:
    #   router_key_t = rms_nrm( B * rms_nrm(sentence_summary) + (1 - B) * rms_nrm(token_t) ) * target
    # while the value path still consumes the live unmixed per-position hidden state.
    # 0.0 (default) = pure per-token routing on instruction tokens, byte-identical legacy.
    vlm_instr_anchor_weight: float = 0.0
    # Learned attention pooling for the instruction sentence summary. When True, replaces the
    # uniform token mean over instruction positions with a zero-initialized learned attention
    # scorer (linear -> masked softmax over valid instruction tokens; uniform 1/L at step 0),
    # trained during router warm-ups and frozen downstream. Applies to the VLM anchored router
    # summary and (when `expert_anchor_pool="text"`) the expert anchor summary.
    # Default False = uniform mean pooling, byte-identical legacy.
    instr_attn_pool: bool = False
    # Factorized Product-Key routing with pre-vision Bochner positional RFF on Half 1:
    # Half 1 (q1, K1) routes on frame-invariant pre-vision circular-shift token-bound Random
    # Fourier Features of the instruction tokens; Half 2 (q2, K2) routes strictly on RMS-normalized
    # layer-local token/state features without sentence-anchor mixing. Default False = byte-identical.
    pq_bochner_rff: bool = False
    pq_bochner_src_dim: int = 960
    pq_bochner_gamma: float = 1.4
    pq_bochner_shift: int = 37
    pq_bochner_seed: int = 17
    pq_bochner_inv_tau: float = 8.0
    pq_bochner_margin: float = 0.03
    pq_s2_ratio: float = 0.3375
    vlm_pq_s2_ratio: float = 1.5
    pq_s1_row_band: List[float] = field(default_factory=lambda: [3.0, 6.0])
    vlm_pq_s1_row_band: List[float] = field(default_factory=lambda: [6.0, 10.0])
    # INTERNAL (set by the attach path on the derived per-side config; not a CLI knob):
    # when > 0 on a module's cfg, that module applies memory to the last-N positions only.
    text_span: int = 0
    # INTERNAL mirrors of vlm_image_regions / vlm_image_pool_weights on the derived cfg.
    image_regions: int = 0
    image_pool_weights: List[float] = field(default_factory=lambda: [1.0, 0.5])

    # Affine LoRA slots ("lora + value", only used when value_type="lora"). When True,
    # each slot additionally stores a per-slot bias vector b_i (v_dim), added to the
    # slot's LoRA output before the retrieval-weighted sum:
    #   value_i(x) = slot_up_i @ SiLU(slot_down_i @ x) + b_i
    # Motivation (research_log E40): the homogeneous LoRA form has no constant term —
    # the DC component of a task's correction must be approximated through x's stable
    # cone direction, spending rank on it. A per-slot bias (i) learns the average
    # correction fast and directly (no U·V product coupling — robust to diluted
    # write schedules), (ii) frees the rank budget for the state-dependent residual,
    # and (iii) restores the additive-constant function class of value_type="vector"
    # without handing state-conditionality back to the router. Biases init to zero:
    # flag-on at init is numerically identical to flag-off, and legacy checkpoints
    # (no slot_bias key) load cleanly with biases at zero. Tagged pk_value_param so
    # the TF-IDF write mask, protection, and value optimizer groups apply unchanged.
    lora_slot_bias: bool = False

    # Inference-time CPU offload for slot tensors (slot_down/slot_up when value_type="lora",
    # or values when value_type="vector"). When enabled, the slot tensors are pinned in CPU
    # memory; the forward gathers only the retrieved slot indices and transfers that subset
    # to GPU per call. Numerically identical to the on-GPU path. Intended for inference on
    # memory-constrained GPUs — not for training.
    # Composes with share_groups / vlm_share_groups: each shared table is pinned once by its
    # owning (first) layer and read by every member through the alias; follower tables are
    # never initialised. The VLM route-once fast path is bypassed under offload (its palette
    # gather indexes the GPU table) in favour of the numerically equivalent broadcast path.
    offload_slots_to_cpu: bool = False

    # ---- E61: shared-pair memory tables (one storage serving multiple attach sites) ----
    # Each group lists EXPERT layers (all must be in `layers`) whose modules SHARE one
    # storage — the product keys and the slot tables — aliased to the group's first
    # (lowest) layer at attach time. Per-site query projection, gate, output projection,
    # queues, and statistics stay separate: the shared object is the dictionary (keys)
    # and the content (values); the per-site heads decide how to address and consume it.
    # Sharing keys+values together is deliberate — with per-site keys, slot i would be
    # two unrelated addresses aliasing one memory (hash collision by construction);
    # with shared keys, slot i means the same routing region for every member.
    # Motivation (E59 autopsy): capacity is not binding (worst core50 ~2.4K of 65K
    # slots) — SITES are the valuable axis; sharing decouples site count from parameter
    # count. Mechanism bet (E61 pre-registration): during sequential adaptation each
    # shared slot's content trains under every member's consumption context — a
    # real-distribution analogue of the E58 value-input-noise neighborhood widening.
    # Empty (default) = no sharing = byte-identical legacy behavior.
    share_groups: List[List[int]] = field(default_factory=list)
    # Same, for the VLM tower (members must be in `vlm_layers`).
    vlm_share_groups: List[List[int]] = field(default_factory=list)

    def __post_init__(self):
        # E59: the placement rule must fail at CONFIG time — the model-load path
        # (from_pretrained -> post_load_setup) swallows attach-time exceptions, which
        # would otherwise silently produce a policy with no VLM memory attached
        # (observed: smoke_frozen_prepass mode C). The attach-time guard remains as
        # defense in depth for programmatic construction.
        exp = list(self.layers or [])
        vlm = list(self.vlm_layers or [])
        if self.allow_nonstationary_routing and (self.frozen_prepass or self.use_frozen_base_input_features):
            raise ValueError(
                "memory_layer.allow_nonstationary_routing is the E68 LIVE-addressing ablation switch: "
                "it requires use_frozen_base_input_features=false AND frozen_prepass=false (it must "
                "not be combined with stationary addressing)."
            )
        if exp and vlm and min(vlm) <= max(exp) and not self.frozen_prepass and not self.allow_nonstationary_routing:
            raise ValueError(
                f"memory_layer.vlm_layers {vlm} must all sit ABOVE the highest expert memory "
                f"layer ({max(exp)}) to preserve expert routing stationarity. Set "
                "memory_layer.frozen_prepass=true to lift this constraint (routing inputs then "
                "come from a full memory-free pre-pass; ~+1 forward/step)."
            )
        if self.frozen_prepass and not self.use_frozen_base_input_features:
            raise ValueError(
                "memory_layer.frozen_prepass requires use_frozen_base_input_features=true."
            )
        if not (0.0 <= float(self.vlm_instr_anchor_weight) <= 1.0):
            raise ValueError(
                f"memory_layer.vlm_instr_anchor_weight must be in [0, 1], got {self.vlm_instr_anchor_weight}"
            )
        if float(self.vlm_instr_anchor_weight) > 0.0 and self.vlm_router_pool != "anchored":
            raise ValueError(
                "memory_layer.vlm_instr_anchor_weight > 0 requires vlm_router_pool='anchored'"
            )
        # E61 share-group validation — at CONFIG time for the same reason as the
        # placement rule above (the load path swallows attach-time exceptions).
        def _check_share_groups(groups, members, tower):
            seen: set[int] = set()
            for g in groups or []:
                gl = [int(x) for x in g]
                if len(gl) < 2:
                    raise ValueError(f"{tower} share group {gl}: needs >= 2 layers to share")
                if gl != sorted(gl) or len(set(gl)) != len(gl):
                    raise ValueError(f"{tower} share group {gl}: must be strictly increasing")
                bad = [x for x in gl if x not in members]
                if bad:
                    raise ValueError(
                        f"{tower} share group {gl}: layers {bad} are not attached {tower} "
                        f"memory layers {members}"
                    )
                dup = [x for x in gl if x in seen]
                if dup:
                    raise ValueError(f"{tower} share groups overlap on layers {dup}")
                seen.update(gl)

        _check_share_groups(self.share_groups, exp, "expert")
        _check_share_groups(self.vlm_share_groups, vlm, "vlm")
        if self.share_groups and (self.layer_ranks or []):
            rank_by = {li: int(r) for li, r in zip(exp, list(self.layer_ranks))}
            for g in self.share_groups:
                rs = {rank_by[int(x)] for x in g if int(x) in rank_by}
                if len(rs) > 1:
                    raise ValueError(
                        f"expert share group {list(g)}: layer_ranks differ {sorted(rs)} — a shared "
                        "slot table needs one rank across its members"
                    )
