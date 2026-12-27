# GLM-5.2: putting the guessing layer back

## In plain words

**The problem.** GLM-5.2 is released with a small extra layer that guesses the next token. When a guess is right, one step of the big model gives two tokens instead of one. The versions for Macs that we knew had lost this layer.

**What we did.** We took the layer from the original release, compressed it and built the loop that checks its guesses.

**What it brought.** Depending on the text, 46 to 82 % of the guesses were right, and the answers stayed the same. But on our two Macs a check cost about as much time as it saved. So we left it switched off, and wrote down where the time goes and what did not help.

- Measured from 3 to 5 July 2026, published on 23 July 2026 as [a gist](https://gist.github.com/aidiffuser/a5224a5e8d2fb9376c547b39b16fcb17).
- *α* is the share of accepted drafts.
- The other two pages on this model: [reading long texts](../glm52-sparse-prefill/) and [three gains and six dead ends](../glm52-kernel-gains/).

## What has changed since

Checked on 27 December 2026.

- **On one Mac it pays.** oMLX built the same idea with up to three guesses in a row and took GLM-5.2 from 15.6 to 17.9 tok/s on one M3 Ultra ([#2113](https://github.com/jundot/omlx/pull/2113), merged on 8 July 2026).
- **Mac versions with the layer exist now,** oMLX's own for one ([a user looked](https://github.com/jundot/omlx/pull/2113#issuecomment-4949823538)). mlx-lm still drops the layer when it loads a model.
- **With newer models it pays on two Macs too.** TensorFold took GLM-5.3, the next model of this kind, from 21 to 31 or 32 tok/s on two M5 Ultra with its guessing layer, and the replies stayed the same ([1.0.8](https://github.com/ashhart/TensorFold/releases/tag/v1.0.8), 12 October 2026). Our DeepSeek-V4.1-Flash went from 48 to 82 tok/s on two M3 Ultra, with cures for the three costs listed in section 6: the rows of a check share the reading of the weights and the search, and the GPU no longer waits for the host. See [drafts that never change a word](../deepseek-v41-drafting/).
- **The "law" in section 8 is too strong.** MLX does not refuse a second graph. It waits once more than ten command buffers are under way ([source](https://github.com/ml-explore/mlx/blob/v0.32.0/mlx/transforms.cpp#L270)), and one token of a large model alone can take over 200 ([why the GPUs kept waiting](../two-mac-decode-anatomy/)). Smaller work can be queued: the V4.1 drafting queues its next guesses behind a check that is still running.
- **The first negative result in section 1 does not hold everywhere.** In oMLX's build the radix selection was faster than `argpartition` for a single row ([measured here](https://github.com/jundot/omlx/pull/2245#issuecomment-5008209284)).

---

*What follows is the gist, word for word. Only the lost link behind [exo] works again.*

[exo]: https://github.com/exo-explore/exo

# Restoring GLM-5.2's amputated MTP layer for self-speculative decoding on Apple silicon

**Setup:** GLM-5.2 (DQ4plus-q8, ~465 GB) running tensor-parallel across 2× Mac
Studio (512 GB unified memory each, ~1 TB total) connected via Thunderbolt RDMA
(JACCL), on [exo]. Our previous work on this cluster made *prefill* sparse and
fast (native sparse-MLA attention + fused indexer kernels — see the companion
writeup: https://gist.github.com/aidiffuser/9772bbfb37d330cf7ea24e884e25a5bb). This report covers the **decode** side: a measured
breakdown of where each generated token's time goes, and our project to restore
GLM-5.2's multi-token-prediction (MTP) head — which, as far as we can tell,
**every MLX checkpoint in circulation silently lacks** — to get speculative
decoding without a separate draft model.

Status (2026-07-04, updated): loop live and lossless; depth ladder measured
(crossover at 80-130k); draft-confidence gate calibrated and validated
(strictly-non-worse). §6-7 have the full story; v2 (pipeline-preserving
accept) is the shipping moment.

## 1. Where a decode token's time goes

Measured on this cluster (bf16 KV cache, JACCL): decode runs ~21.5 tok/s at
shallow context, degrading to 15.6 @133k and 13.9 @306k on the mxfp4 arm; the
DQ4plus-q8 arm runs ~15.5 tok/s at 40k (heavier weight reads). Decomposition:

- **Fixed cost** (~46-65 ms/token depending on quant): MoE expert weight reads
  (dominant), ~150 collective ops per token (one o_proj all-gather per layer
  plus one all-sum per MoE layer, × 78 layers), the 78-layer top-2048 KV
  gathers, and kernel-dispatch overhead.
- **Depth tax** (+25 ms @306k): ~75% of it is the DSA indexer scan — the 21
  "full" indexer layers each score the new query against *every* cached key,
  O(S) per token. Measured ~0.9 ms/layer @306k (dispatch-corrected), running at
  only 60-130 GB/s effective on a ~700 GB/s machine — kernel-shape-bound, not
  physics-bound.

Negative results worth publishing (so nobody re-chases them):

- **Radix-select top-k is *slower* than `argpartition` at decode** — one query
  row = one threadgroup = a starved GPU. The same kernel that wins prefill by
  large margins loses at L=1; our prefill kernels' `s>1` guard turns out to be
  exactly right.
- The fused indexer scorer padded to its 64-row tile at L=1 wastes 64× compute.
- GEMM-reshaping the scan (`[S,128]@[128,32]`) and `mx.compile` yield ~10-15%
  at best, and compile retraces every token because S grows.
- The serving loop itself is innocent: already `async_eval`-pipelined, GPU-side
  sampling, O(1) streaming detokenization.
- Methodology: MLX microbenchmarks carry a ~0.37 ms per-`mx.eval` dispatch
  floor on this hardware. Isolated sub-millisecond op timings are dominated by
  it; subtract the floor or you will misattribute costs (the real model
  amortizes dispatch across one graph per token).

Conclusion: scan optimizations cap out at ~5-8% for typical (≤40k) working
contexts. The big multiplicative lever is **MTP self-speculative decoding** —
draft one token with the model's own MTP head, verify two positions per
forward. Decode is bandwidth-bound, so an L=2 verify re-reads attention/dense
weights once; the MoE expert reads roughly double (two tokens route to mostly
different experts), which is the main headwind on the multiplier.

## 2. The MTP layer exists — everyone just throws it away

GLM-5.2 ships `num_nextn_predict_layers: 1`: a full MTP block as layer 78.
Three findings, each independently verified:

1. **mlx-lm deletes it at load**: `deepseek_v32.py::Model.sanitize` drops every
   tensor with layer index ≥ `num_hidden_layers` (the code comment literally
   says "Remove multi-token prediction layers").
2. **The community quants never contained it**: both `GLM-5.2-DQ4plus-q8` and
   `GLM-5.2-mxfp4` top out at layer 77 — the head was amputated at conversion
   time, so no amount of re-quantizing recovers it.
3. **The original bf16 release has it intact**: `zai-org/GLM-5.2` layer 78 is
   791 tensors concentrated in ~5 shards (~27 GB of a ~1.5 TB repo): `eh_proj`
   (2d→d), `enorm`/`hnorm`, `shared_head.norm`, a complete MLA attention
   **with its own DSA indexer**, and a full 256-expert MoE.
   (`index_share_for_mtp_iteration: true` refers to multi-step drafting
   sharing top-k indices — the layer is not indexer-less.) Embedding and
   lm_head are shared with the main model, so they need no extra download.

Restoration is therefore surgical: download 5 shards, extract one layer,
quantize it to match the serving checkpoint, and load it as a **sidecar** —
the main checkpoint files are never modified.

## 3. Restoration pipeline (done, validated offline)

- **Extract**: layer-78 tensors from shards 00270-00274 → 9.95B params,
  19.9 GB bf16, every shape matching the config-derived architecture.
- **Transform**: reproduce exactly what mlx-lm's converter does to main layers
  — stack the 256 per-expert tensors into fused SwitchGLU tensors, and split
  `kv_b_proj` per head into the absorbed `embed_q`/`unembed_out` projections.
- **Quantize through the module itself** (instantiate the MTP module,
  `nn.quantize` with a per-path recipe, save its parameters), so the loader and
  the weights can never drift:
  - DQ4plus-q8 arm: q8 for attention/indexer/shared-expert/eh_proj, 4-bit g64
    for routed gate/up, 5-bit for routed down (recipe decoded from the prod
    checkpoint's quant map) → **6.15 GB**.
  - mxfp4 arm: uniform 4-bit mxfp4 g32 → **5.29 GB**.
  - Loader roundtrip is **bit-identical** for both arms.
- **Module**: DeepSeek-V3-style draft head,
  `draft = lm_head(shared_head_norm(Layer78(eh_proj(cat(enorm(embed(y)), hnorm(h_prenorm))))))`,
  where `h_prenorm` is the main model's last-layer hidden *before* the final
  norm. Tensor-parallel `shard()` mirrors the main model's scheme. Validated by
  a 2-rank localhost-ring test: max divergence vs unsharded 0.25% (bf16
  reduction reorder), covering both the indexer top-k prefill path and the L=1
  decode gather path.
- **Cost**: one MTP decode step is 4.55 ms (DQ4 arm) / 1.64 ms (mxfp4)
  unsharded at short context, including the ~0.4 ms dispatch floor — small
  against a ~65 ms token.

## 4. Measuring α before building the speculative loop

Before wiring draft-verify into the engine, we measure the acceptance rate the
MTP head would achieve on live traffic. The trick: the serving engine samples
token y_{t+1} *outside* the model and feeds it back as the next forward's
input — so **each call's input token is the ground-truth answer to the
previous call's draft**. An env-gated probe runs the MTP block alongside
normal serving (replicated on each tensor-parallel rank: no new collectives,
no output changes): it pairs `embed(t_{i+1})` with the stashed pre-norm hidden
`h_i` (chunk-safe across prefill chunks), maintains its own KV cache, drafts
greedily, and scores each draft against the next call's actual input token.

Real-world wrinkles worth recording: production serving trims and reuses KV
prefixes across requests (even with disk persistence off), and batched caches
expose offsets as arrays. The probe survives this by (a) guarding sequence
continuity via cache offsets, and (b) **resyncing at any prefill-sized call**:
it restarts its KV cache empty at that boundary — RoPE is relative, so the
constant position shift is harmless, and the only cost is a small context hole
before the resync point.

Expectation from the literature and vendor serving: greedy-draft acceptance
~0.85+ at temp 0, realistically ~0.6-0.8 for temp-1.0 workloads.

### Measured α (live cluster, 2026-07-03)

400-token generations against the production DQ4plus-q8 deployment, probe
running inside normal serving, ~384-400 scored drafts per segment:

| Workload | Temperature | α (greedy draft = actual sample) |
|---|---|---|
| Technical explanation | 0.0 | **0.79** |
| Technical explanation | 1.0 | **0.70** |
| Creative fiction | 1.0 | **0.66** |

Two notes that make these numbers *conservative*:

- The probe scores **exact top-1 match** between the greedy draft and the
  engine's sampled token. Real speculative rejection-sampling also accepts
  probabilistically when tokens differ (accept with prob min(1, p/q)), so
  deployed acceptance ≥ measured α at temperature > 0.
- The 9.95B-parameter draft head achieves this **through 4/5-bit quantized
  routed experts** — the bf16 head should only do better.

Projected end-to-end decode speedup at these α values (tokens/step = 1+α;
step cost = base + doubled MoE expert reads + ~3 ms MTP): **1.25× (creative,
temp 1) to 1.35-1.45× (technical)** on this cluster, improving with context
depth (the fixed extra cost shrinks relative to a slower base) and stacking
with any future decode-scan kernel work.

Also validated live along the way: the probe followed the serving engine's
real cache choreography — per-request full-prompt prefill, two decode steps,
a rewind-by-2 to the prompt boundary, chunked re-prefill with prefix reuse at
nonzero offsets — via the ring-buffer rewind + resync mechanics described
above. These same mechanics are exactly what the production speculative loop
will need (KV trim on rejection is structurally identical to following a
rewind), so the probe doubles as a de-risking exercise for the engine work.

## 5. Roadmap

1. ~~Extract + transform + quantize + validate the MTP block~~ (done)
2. ~~α measurement on the live cluster~~ (done: 0.66-0.79, see §4)
3. The speculative loop in the engine: draft → L=2 verify → accept/reject →
   KV trim on reject. Hard parts: tensor-parallel-synchronized acceptance
   decisions (all ranks must decide identically), cache-trim hygiene alongside
   prefix persistence, and a small-L guard so the fused indexer kernel's
   64-row tiles don't penalize L=2 verify forwards.
4. Beyond: multi-token drafting (the head supports iterative drafting via
   `index_share_for_mtp_iteration`), and a decode-shaped fused indexer scan
   kernel to also kill the depth tax (worth ~+20% at 300k, on top of MTP).

## 6. The live A/B: parity, three bugs, and a plot twist

We built the loop (draft-then-verify, sample-then-match — provably lossless at
any temperature; a rejected draft appears to the tracker as a cache rewind its
ring machinery already handles), gated it behind an offline byte-equivalence
test (stock vs all-reject vs all-accept arms must produce identical tokens on
the real batched generator — the all-accept oracle eliminated 24/49 forwards),
and took it to the cluster.

The live runs immediately earned their keep by finding three real bugs:

1. **A telemetry division-by-zero** crashed the serving process at exactly the
   128th drafted token. (Ours. Embarrassing. Fixed.)
2. **The dense L>1 attention branch decompresses the entire latent KV** through
   the absorbed projections — ~37 GB of transients per verify step at 17k
   context. Small-L forwards now always take the sparse gather, which is
   decode-shaped and flat in context.
3. **The native sparse-MLA kernel starves at L=2**: a prefill-shaped kernel
   tiling over queries collapses to near-zero occupancy for a two-query verify
   — ~7 ms/layer × 78 layers = a 600 ms/step monster at 17k, caught red-handed
   by per-phase timing barriers (verify: 600 → 94 ms after gating the kernel to
   q_len ≥ 64). The same lesson as our earlier finding that radix-select loses
   to argpartition at L=1: **prefill-shaped kernels are pathological at
   decode-shaped sizes; guard every one of them.**

Final clean numbers (temp 1.0, 400-token generations, warmed):

| arm     | short context | 16.7k context |
|---------|---------------|---------------|
| stock   | ~18.5-19.5 tok/s | ~17.2 tok/s |
| spec v1 | ~16.8         | ~16.4         |

Live acceptance matched the probe (α = 0.66-0.82), memory stayed flat, outputs
stayed coherent, and the two tensor-parallel ranks never diverged.

**The plot twist:** our own fused-indexer prefill work had flattened stock's
decode depth tax — stock now decodes nearly depth-flat through ~20k context —
which shrank exactly the window MTP speculation was designed to exploit. The
remaining ~36 ms/step of speculative overhead decomposes as: ~20 ms of
graph-build serialization (the mid-step accept decision breaks the engine's
async double-buffering), ~15 ms of MoE expert double-reads (fundamental — two
tokens route to mostly different experts), and ~12 ms of L=2 indexer scan.

**Where the win still lives:** (a) a deferred-accept redesign that preserves
the async pipeline (reclaims the 20 ms; projected 1.15-1.4×), (b) multi-token
drafting (amortizes the fixed toll; ~2.1+ tokens/step at α≈0.7), and (c) deep
context (>100k) where stock's decay outpaces the toll's own O(S) component.
Parity today, with the overhead budget fully itemized — the next session knows
exactly what to cut.

## 7. The depth ladder, and a confidence gate that works

Next day, tokenizer-calibrated payloads (41k/83k/136k real tokens), both arms,
temp 1.0, deliberately pessimistic content (repetitive-document summarization;
α at depth 0.57-0.60 vs 0.70-0.77 on technical prose):

| depth | stock | spec v1 | spec v1 + confidence gate |
|-------|-------|---------|---------------------------|
| short | 19.2  | ~20.5   | 19.9                      |
| 40k   | 16.9  | 15.6    | **16.7**                  |
| 80k   | 15.8  | 15.7    | —                         |
| 130k  | 15.0  | 15.2    | **15.2**                  |

**The crossover is real and sits at 80-130k** for this α (shallower for
higher-α content). The baseline, meanwhile, is flatter than our own projections
assumed — the prefill-era indexer work reduced decode's depth decay to
~0.11 ms per 1k tokens of context.

The margin experiment is the highlight. We logged the draft head's top1-top2
logit gap against every accept/reject (896 drafts): acceptance is 28% below a
margin of 0.5, 51% at 1-2, 80% at 2-4, 96% at 4-8, and 100% above 8 — the
draft head *knows when it knows*. Gating speculation at margin ≥ 2 (skip the
verify, run a plain step, eat only the ~4 ms draft) speculates on ~45% of
steps at a live-measured α of 0.82-0.90, and turns the table strictly
non-worse everywhere while keeping the depth win.

We are deliberately NOT enabling this in production yet: parity at typical
working depth doesn't justify a new serving component. The gate's real value
is as a multiplier on the v2 pipeline fix — with the serialization toll
removed and speculation concentrated on 0.88-acceptance steps, the same
measured curves project **+13-15% across the whole 40k-130k working range**.
That is the shipping moment, and every input to that projection is now a
measurement rather than an assumption.

---

## 8. Deferred accept, measured — and the MLX dispatch-admission law (2026-07-05)

We built the pipeline fix (design "A(b)", deferred accept). Summary of the
design: never read the accept decision in the step that computes it. Park
everything the decision touches as a lazy bundle (`z`, bonus, `accepted`,
margin, draft, the verify's hidden), issue it async, and resolve it at the
NEXT step's entry — after optimistically constructing that step's verify
under the accept assumption (the 60-90% case). On reject, the optimistic
graph was never issued, so restoring snapshotted cache handles drops it with
zero dead execution; the rebuild on the true sample is the only bubble.

Two implementation facts worth stealing:

- **MLX arrays mutate through the wrapper.** `a[...] = v` and `a += v` rebind
  the original Python object's internal array, so a plain reference does not
  snapshot anything. Snapshots must hold derived wrappers
  (`a.reshape(*a.shape)` — 320 of them cost 0.14 ms), and they must be
  dropped-or-restored BEFORE the next `async_eval`: a live second reference
  to a KV buffer blocks MLX's buffer donation and turns every in-place cache
  write into a full-buffer copy.
- The byte-equivalence gate (stock / always-reject / always-accept /
  interleaved accept-reject / finish-edge / forced-flush arms, all
  byte-identical at temp 0, rejects adding zero forwards) caught exactly one
  bug across the whole build. Correctness was never the problem.

### What the live cluster said

`build=6.9  wait=0.0  commit=89.8 ms` — the optimistic build overlapped
fine (7 ms), the decision was free… and the serialized execution re-surfaced
inside the *issue* call. Microbenching MLX dispatch semantics directly
(M3 Ultra, MLX current as of 2026-07):

```python
x1 = chain(a, 30)            # ~387 ms of chained matmuls
mx.async_eval(x1)            # returns in 0.4 ms (GPU idle)
x2 = chain(x1, 30)
mx.async_eval(x2)            # blocks 337 ms  ← while x1 executes
# same result on a second stream (300 ms)
# same result for a fully INDEPENDENT graph (378 ms)
# chained dispatches admit at depth ~1: 0.3 / 194 / 190 ms
```

**`mx.async_eval` admission is globally serialized on in-flight work.** You
cannot enqueue a second large graph while one executes — dependent or not,
same stream or not. The only thing any chained-decode pipeline can overlap
on current MLX/Metal is the pure Python between dispatches (~7 ms/step
here). The "20-26 ms of graph-build serialization" we measured in the
synchronous flow was mostly kernel encode + dispatch admission, which cannot
be hidden. This bounds stock decode's async double-buffering too — its
overlap was always the Python slice, never the build.

### The re-ladder (temp 1.0, warmed, same payloads and method for all six
cells; acceptance on this day's summarize content: 0.46-0.48)

| warm tok/s     | 40k   | 130k  |
|----------------|-------|-------|
| stock          | 15.27 | 14.59 |
| spec, sync v1  | 15.04 | 13.28 |
| spec, deferred | 14.96 | 14.54 |

- Deferred vs sync (same day): 0% at 40k, **+9.5% at 130k** — the deferral
  genuinely pays where steps are long. It is strictly ≥ v1 everywhere.
- Deferred vs stock: −2% at 40k, a tie at 130k. At acceptance ≈ 0.47, no
  speculative variant beats plain decode at ≤ 130k. Earlier technical-prose
  content drew acceptance 0.70-0.79 — content moves acceptance more than
  any optimization we've built, and with it the entire verdict.
- Health under load: 278+ reject snapshot/restore cycles, memory flat at
  270 GB, ranks never diverged, outputs coherent.

### Verdict

Correctness-complete, shelved for performance. The projection in §7 assumed
the serialization was ours to remove; most of it turned out to be framework
dispatch admission. Revisit when any of these change: MLX gains real
dispatch pipelining for large graphs; the serving workload is high-acceptance
content (0.7+); or the L=2 verify gets cheaper (indexer-scan diet) so the
toll shrinks below the depth savings. Negative results are results.
