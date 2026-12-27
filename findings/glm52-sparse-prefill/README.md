# GLM-5.2: reading long texts without the giant table

## In plain words

**The problem.** GLM-5.2 does not weigh the whole text for every token. A small helper, the indexer, gives every earlier token a score, and the model then looks only at the best 2,048. This helper was the last part that got slower and hungrier with the length of the text: for every 4,096 tokens it read, it wrote tables of scores into memory (32 GiB each at 131,000 tokens), only to add them up.

**What we did.** Kernels from oMLX, which we built into exo on two Macs, add up as they go and never write such a table.

**What it brought.** Reading 133,000 tokens takes 11.6 minutes instead of 15.3, and 13 GB of extra memory on each Mac instead of 52. The model found every hidden fact in texts of up to 539,000 tokens.

- Measured from 2 July 2026 on, published on 23 July 2026 as [a gist](https://gist.github.com/aidiffuser/9772bbfb37d330cf7ea24e884e25a5bb).
- The other two pages on this model: [three gains and six dead ends](../glm52-kernel-gains/) and [the guessing layer](../glm52-mtp/).

## What has changed since

Checked on 27 December 2026.

- **The MLX bug is repaired.** The sum that silently gave zeros on very large tables ([mlx#3784](https://github.com/ml-explore/mlx/issues/3784)) works since MLX v0.32.4 ([#4437](https://github.com/ml-explore/mlx/pull/4437)). mlx-lm steps around it since v0.32.0, with a fix of ours ([#1454](https://github.com/ml-explore/mlx-lm/pull/1454)).
- **mlx-lm can read this way itself now:** sparse prefill for GLM-5.2 ([#1997](https://github.com/ml-explore/mlx-lm/pull/1997)) and a Metal kernel for it ([#2027](https://github.com/ml-explore/mlx-lm/pull/2027)), both by others, in its main branch since 23 October and 5 November 2026, not yet in a release.
- **Twelve days later reading got another 4.5 % faster:** see [three gains and six dead ends](../glm52-kernel-gains/).

---

*What follows is the gist, word for word, with two exceptions: one internal name is left out, marked [...], and the lost link behind [exo] works again.*

[exo]: https://github.com/exo-explore/exo

# GLM-5.2 fused sparse-indexer kernels on Apple silicon — validation results

**Setup:** GLM-5.2 (DQ4plus-q8, ~465 GB) running tensor-parallel across
**2× Mac Studio (512 GB unified memory each, ~1 TB total)** connected via
Thunderbolt RDMA (JACCL), on [exo]. GLM-5.2 uses DeepSeek-style sparse attention
(DSA): a lightweight "indexer" scores all past tokens and selects the top 2048
for each query to attend to. Prior work on this cluster already made the
*attention* side sparse and fast (a pure-MLX sparse-gather prefill, then a native
Metal sparse-MLA kernel — vendored from jundot/omlx#1984). After that, the
**indexer itself was the last part of prefill still scaling with context length**
— both in time and in memory.

This report validates the final step: the **fused indexer kernels** from the same
upstream PR (`dsa_indexer_scores` + `dsa_topk_indices`), integrated behind the
`EXO_GLM_INDEXER_KERNEL=1` flag (repo branch [...], merged).
All measurements 2026-07-02, chunked prefill (4096), temp 0, KV disk persistence
off (every benchmarked prefill is cold unless noted). In each A/B the ONLY
variable is the fused-indexer flag; the sparse-attention kernel is ON in both arms.

## What the fused kernels change

Unfused, the indexer materializes a per-head score tensor `[1, 32, 4096, S]` —
**32 GiB of bf16 at S=131k, written and re-read for every indexer layer and
every 4096-token chunk** — then reduces the 32 heads and runs a full
`argpartition` over all S positions. (That tensor is also the exact trigger
shape of an MLX reduction bug we root-caused and filed as ml-explore/mlx#3784:
`mx.sum` over a non-last axis of certain large strided tensors silently returns
zeros, which corrupted top-k selection past ~128k context.)

The fused Steel-GEMM kernel computes the head-summed scores **directly** into
`[1, 1, 4096, S]` with fp32 accumulation — the per-head tensor never exists —
and a streaming two-round radix-select replaces the argpartition. The MLX bug
loses its trigger surface entirely, and the indexer's memory traffic drops
~30-100×.

## Indexer step in isolation (offline harness, real module, real dims)

| Context | Speedup | Peak transient (unfused → fused) |
|---|---|---|
| 32,768 | 8.2× | 10.4 → 1.0 GiB (10.5×) |
| **131,072 (=2^17, the MLX-bug shape)** | **9.3×** | **41.6 → 3.7 GiB (11.4×)** |
| 140,000 (non-64-multiple: exercises padding) | 7.3× | 44.4 → 3.9 GiB (11.3×) |

Selection fidelity: both paths quantize scores to bf16, so top-2048 picks near
the selection threshold sit in a rounding-noise band (the unfused path rounds
after each of 31 sequential adds; the kernel rounds once after fp32
accumulation). Against independently recomputed fp32 ground truth, the fused
kernel's selection is **more faithful than the unfused path**: 0.9957 vs 0.9902
mean top-2048 overlap at 131k.

## End-to-end prefill A/B (same prompt, same day, cold, 2-node cluster)

| Context | Arm | Prefill | tok/s | Speedup | Peak footprint/node |
|---|---|---|---|---|---|
| 45,619 | unfused indexer | 250.0s | 182.5 | — | — |
| 45,619 | **fused** | **222.1s** | **205.4** | **1.13×** | — |
| 132,994 | unfused indexer | 915.7s | 145.2 | — | 286 GB |
| 132,994 | **fused** | **695.2s** | **191.3** | **1.32×** | **247 GB** |

- Weights are ~234 GB/node, so the **prefill transient at 133k drops from
  ~52 GB to ~13 GB per node (4×)** — ~78 GB freed cluster-wide.
- Per-chunk rate is near-flat fused (205 @ 45k → 191 @ 133k, ~7% decay) vs
  clearly decaying unfused (182 → 145, ~21%) — the gap widens with depth.
- Needle recall 2/2 both arms; decode throughput unchanged.
- **Metrics scope:** tok/s is the end-to-end cluster rate (both nodes process
  the same tokens in lockstep under tensor parallelism — do not multiply by
  node count). Memory is per-node; cluster totals are ~2×.

## Long-context recall ladder (needle-in-haystack with teeth)

Neutral harness: 15 facts planted at 5 depth positions + decoy variants +
cross-context questions, temp-0. Pass = recall ≥90%, worst position ≥80%,
zero decoy hits. Fused-indexer arm:

| Real prompt tokens | Recall | Worst pos | Decoys | Cache state | Prefill | avg tok/s |
|---:|---|---|---|---|---:|---:|
| 95,908 | 100% | 100% | 0 | cold¹ | 692s | 138.7 |
| 166,979 | 100% | 100% | 0 | 18k cached | 837s | 199.5 |
| 256,983 | 100% | 100% | 0 | 30k cached | 1,340s | 191.8 |
| 306,497 | 100% | 100% | 0 | 48k cached | 1,609s | 190.5 |
| 348,117 | 100% | 100% | 0 | **cold¹** | 2,302s | 151.2 |
| **539,286** | **100%** | **100%** | **0** | **cold¹** | **3,891s** | **138.6** |
| 306,497 (mxfp4) | 100% | 100% | 0 | cold¹ | 1,980s | 154.8 |

¹ Cold rows include the ~2.5-min model load in the prefill time (the ladder's
timer starts at the request); the cached rows ran against a warm instance.
Every tier passed with a perfect score.

**Memory during the ladder** (runner phys footprint via `footprint`, sampled
every 5s on one node; the other node holds a symmetric shard): peak
**392 GB of 512 GB**, reached near the end of the 539k prefill — that is
~234 GB weights + ~48 GB KV cache + transients, with the remainder consistent
with MLX's buffer pool retaining freed chunk-transients (see the decode
observation below). Every run left >100 GB of per-node headroom.

- The 539k run **crosses the 2^19 = 524,288 chunk boundary** — the next octave
  of the 2^17 shape behind the original >128k collapse. The chunk ending exactly
  at 524,288 ran at neighbor cadence (36.7s vs 36.2-36.5s) — no cliff — and the
  deepest needle (planted past the boundary) was recalled. To our knowledge the
  deepest structured-recall validation published for this model class on Apple
  silicon.
- Cold deep prefills (incl. ~2.5 min model load): 348k in 2302s (151.2 tok/s
  avg), 539k in 3891s (138.6 tok/s avg); instantaneous rate at 539k depth
  ≈ 130 tok/s. The depth slope stays linear (~25-30 µs/token), no knees.
  Naive 1M-token projection: **~2.2 h cold prefill at ~330-350 GB/node peak** —
  comfortably inside 2×512 GB. The unfused path cannot reach 1M at all: its
  per-head score transient alone would need ~256 GiB per layer-chunk.
- **Quant cross-check:** the same 350k tier (306,497 tokens, cold) on the 4-bit
  **mxfp4** quant also scores **100% recall / 0 decoys**, at essentially the same
  prefill rate (154.8 vs 151.2 tok/s incl. load) — long-range retrieval survives
  4-bit intact. Prefill speed is quant-insensitive (compute-bound; chunked
  prefill amortizes weight reads); decode is where quants differ (bandwidth-bound:
  mxfp4 ~21 tok/s shallow vs ~17 for the mixed 4/8-bit quant). Reasoning-quality
  comparison between quants: in progress.
- Two production bugs found incidentally by the depth sweep, both fixed:
  (1) the runner scanned every prompt for internal debug-trigger magic strings
  and killed itself when a source-code-padded 400k context happened to contain
  them — now gated behind an env var; (2) hard-killed clusters can orphan a
  runner subprocess that holds ~313 GB of Metal memory at 6 GB RSS (and the
  RDMA queue pairs), poisoning later placements — launch scripts now sweep
  orphans; a runner parent-death watchdog is tracked as the root fix.

## Quant comparison: mxfp4 vs DQ4plus-q8 ("Lite" difference-detection suite)

Question: is the 4-bit mxfp4 quant (~395 GB) behaviorally equivalent to the
mixed 4/8-bit DQ4plus-q8 (~465 GB)? Same prompts, same settings, same cluster,
one variable. Designed for difference-detection rather than leaderboard scores
(~75 min/quant instead of 8-10 h):

| Signal | DQ4plus-q8 | mxfp4 |
|---|---|---|
| HumanEval-50, pass@1 (thinking off) | 100% (50/50) | **100% (50/50)** |
| AIME-2024 first 8, 16k thinking cap | 5/8 | **5/8** — and 5/5 vs 4/5 on the questions both finished |
| Token-distribution probe (24 prompts, greedy, top-5 logprobs) | ref | mean abs delta-logprob **0.014**, p95 0.125, top-5 overlap 80% |
| Needle-in-haystack @ 306k cold (from the ladder) | 100% | 100% |

A damaged quant shows delta-logprobs in the 0.5-2.0 range, top-5 overlap <50%,
and visible task drops. mxfp4 shows none of that: **parity on every axis
measured**, while freeing ~70 GB/node and decoding slightly faster at shallow
depth. (AIME length-truncations hit both quants — the 16k cap is the binding
constraint there, not quant quality; n=8 resolves only coarse gaps by design.)

## Retracted-and-corrected: the "decode degradation" that wasn't

An earlier revision of this doc reported decode degrading ~25% after long
prefills. **That attribution was wrong**, caught by live observation and a
failed replication chain (credit: the human in the loop). The real cause:
our eval harness silently *replaced* the serving instance with one placed on
**MlxRing (TCP) instead of MlxJaccl (Thunderbolt RDMA)** — and per-token
all-reduce latency over 78 layers costs exactly the observed gap (Jaccl
≈21.5 tok/s shallow decode; Ring ≈16). Long prefills, sampler settings,
thinking mode, and `max_tokens` were all exonerated by controlled probes;
decode on a Jaccl instance is fast regardless of prior workload, and the
depth curve (21.5 shallow → ~15.6 @133k → 13.9 @306k) is ordinary O(S)
indexer-scan physics. Lesson for anyone benchmarking multi-node Apple-silicon
clusters: **always log which transport your instance was placed on** — a
placement default can masquerade as a performance regression.

## Honest caveat: bitwise reproducibility

The previous (attention-kernel) step was byte-identical to its fallback; the
fused indexer is not *bit-for-bit* identical to the unfused path: top-2048
selections differ within the bf16 rounding band at the selection threshold
(quantified above — the kernel is the *more* faithful of the two), so temp-0
generations can differ in wording between the two implementations while both
remain correct. That cross-implementation difference is expected and remains.

**Update — run-to-run stability is now fixed (this section is superseded on that
point).** As first written, this section also reported that temp-0 output was
not byte-stable *run-to-run*: the radix-select broke exact score ties in
GPU-scheduling order, and two fully-cold identical 133k runs then produced
differently-worded, equally-correct answers (same facts retrieved; 105 vs 113
tokens). That tie-order race was subsequently root-caused and fixed with a
deterministic prefix-scan output pass (upstream
[jundot/omlx#2243](https://github.com/jundot/omlx/pull/2243), merged): the
selected set became a pure function of the scores, and two fully-cold identical
131k temp-0 runs now produce **byte-identical** generations. The full story is
in the kernel-gains campaign writeup (Ship 1):
https://gist.github.com/aidiffuser/83852977b9df57f070b90699e8ae446f. Note that
temp-0 byte-stability was already conditional under chunked prefill, since chunk
boundaries shift with prefix-cache state. Production traffic samples at temp 1.0
and is unaffected either way.
