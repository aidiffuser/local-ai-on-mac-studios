# GLM-5.2: three gains and six dead ends in one day

## In plain words

In one day three things got better for GLM-5.2 on two Macs:

- **The same question gets the same answer now,** byte for byte, when randomness is switched off. Before, places in the text with equal scores were picked in whatever order the GPU happened to finish, so even the two Macs could look at different places.
- **Reading** a text of 132,000 tokens got 4.5 % faster, because a GPU core now holds two groups of work at a time instead of one.
- **Writing** got 3.4 % faster at 40,000 tokens and 6.7 % at 131,000, because the search through all earlier tokens runs in one go.

Six ideas that did not work are written down too, so that others can skip them.

- Measured on 14 July 2026, published on 23 July 2026 as [a gist](https://gist.github.com/aidiffuser/83852977b9df57f070b90699e8ae446f).
- The other two pages on this model: [reading long texts](../glm52-sparse-prefill/) and [the guessing layer](../glm52-mtp/).

## What has changed since

Checked on 27 December 2026.

- **All three are in oMLX:** [#2243](https://github.com/jundot/omlx/pull/2243) since v0.5.2, [#2244](https://github.com/jundot/omlx/pull/2244) and [#2245](https://github.com/jundot/omlx/pull/2245) since v0.5.4.
- **The third one was changed in review, and gains less there:** 1.7 % at 30,000 tokens and 3.1 % at 125,000, for a single chat without drafts ([measured by oMLX's maintainer](https://github.com/jundot/omlx/pull/2245#issuecomment-5079335330)). Ours copied the whole store of keys at every token. The merged version reads it in place, and exact float32 scores are only an option.
- **The second one holds elsewhere:** the same maintainer measured 1.04 to 1.47 times the speed per call on another M3 Ultra ([the numbers](https://github.com/jundot/omlx/pull/2244#issuecomment-5079334575)). Our test program is public: [glm-dsa-bench](https://github.com/aidiffuser/glm-dsa-bench).
- **mlx-lm and exo can serve GLM-5.2 now:** mlx-lm's main branch since 23 October 2026 ([#1410](https://github.com/ml-explore/mlx-lm/pull/1410)), exo's since 1 November ([#2512](https://github.com/exo-explore/exo/pull/2512)). Before that, stock exo read this model wrongly beyond 2,048 tokens. Of our [#1454](https://github.com/ml-explore/mlx-lm/pull/1454) mlx-lm took the repair of a silent error, not the faster reading.

---

*What follows is the gist, word for word.*

# GLM-5.2 on 2× Mac Studio: a one-day kernel-gains campaign — 3 shipped wins, 6 documented dead ends

*(Continues two earlier writeups: the fused sparse-indexer prefill work
(https://gist.github.com/aidiffuser/9772bbfb37d330cf7ea24e884e25a5bb) and the MTP speculative-decode
investigation (https://gist.github.com/aidiffuser/a5224a5e8d2fb9376c547b39b16fcb17). Setup as before: GLM-5.2, tensor-parallel across 2× Mac Studio
M3 Ultra 512GB over Thunderbolt RDMA, MLX-based stack with the DSA kernels vendored from
jundot/omlx#1984.)*

We ran a structured research pass over the whole kernel stack — roofline adjudication, a
measurement pack, real-activation capture, adversarial verification of every candidate — then
built and shipped the survivors in the same day. Everything below is measured, and the three
fixes are now PRs to upstream omlx: [#2243](https://github.com/jundot/omlx/pull/2243),
[#2244](https://github.com/jundot/omlx/pull/2244), [#2245](https://github.com/jundot/omlx/pull/2245).

## Ship 1 — the top-k tie race (correctness): your TP ranks may disagree right now

The DSA radix top-k's output pass assigns slots with bare `atomic_fetch_add`: entries tied at
the threshold key RACE for the remaining slots. On real GLM-5.2 activations at S=131k the
rank-2048 threshold carries **47–180 exact bf16 ties per query row** (decode: mean 122, max
1096) — the selected *set* changed on ~80% of rows across 20 identical re-runs. Consequences:
temp-0 is not byte-reproducible, and tensor-parallel replicas computing the indexer redundantly
can attend to *different keys*. Fix: a raking prefix-scan output pass (greater keys in index
order, ties lowest-index-first) — output becomes a pure function of the scores, for
+0.87ms/layer-call ≈ 0.1% of a chunk. After shipping: two fully-cold identical 131k temp-0 runs
produce **byte-identical** generations. (PR #2243)

## Ship 2 — sparse-MLA occupancy: the kernel wasn't memory-bound at all

The sparse-MLA attention kernel measured ~19% of compute peak. The decisive diagnostic: feed it
a "samekeys" input (every row gathers the SAME 2048 keys — perfect cache reuse, ~zero device
traffic) → **same speed as real inputs**. Not memory-bound; occupancy-bound: at BK=256 its
~24KB threadgroup memory fits ONE threadgroup per core, so ~500 barrier-separated staging
phases serialize with nothing to hide behind. BK=128 → 2 resident/core → **100.3→83.2ms per
layer-call @131k** (real index patterns), +4.5% end-to-end prefill on a cold 131,870-token
prompt (199.9 vs 191.3 tok/s). Identical error vs fp32 ground-truth attention. (PR #2244)

## Ship 3 — fused decode scan: the depth tax, halved at the kernel level

Every decoded token re-scores ALL past tokens on 21 indexer layers (the decode "depth tax").
The op chain materializes four S-sized tensors per layer per token (32-94 GB/s effective). One
kernel — thread-per-key, heads threadgroup-resident, vec4 dots, fp32 accumulate, **fp32 scores
out** (selection then matches fp32 ground truth exactly, overlap 1.0) — takes the 21-layer
scan+select from 13.9→8.0ms @306k (1.74×). Live, streaming steady-state decode:
**+3.4% @40k, +6.7% @131k**, growing with depth (~+15% projected @539k). (PR #2245)

## The dead ends (worth more than the wins, honestly)

- **Quest-style certified box-bound pruning is structurally incompatible with signed-weight
  lightning indexers.** On real activations the prune rate is 0.0%: the true rank-2048
  threshold is NEGATIVE (the indexer's head weights are signed), while any coordinatewise box
  bound must drop the negative-weight heads — stranding it ~360 points above the threshold.
  Bounds valid, useless. We know of no prior published note on this incompatibility.
- **The prefill scorer is already at ~76% of peak** (21.9 TF sustained of 28.6 on M3 Ultra) —
  measured, so every scorer micro-tuning idea is Amdahl-dead. Only work-reduction pays.
- **Bigger prefill chunks don't reduce indexer work** — per-scan cost ∝ chunk size; total slope
  is chunk-size-invariant. (Refuted with math AND the decisive test design.)
- **Register-prefetch pipelining spills catastrophically** on Metal past ~40 live halfs/thread
  (441ms vs 100ms baseline); narrow-threadgroup fragment-reuse (wm=2) also loses.
- **Decode top-k reuse across steps is riskier than it looks**: per-step top-2048 overlap on
  DSA-style indexers measures only 35-50% deep in context (matches recent literature).
- **Never trust kernel timings while a prefill runs on the same GPU** — we measured 2-4×
  inflation. Idle-GPU only.

## A macOS deployment trap that will eat your evening

If you `cp` a rebuilt Metal extension **over** a `.so`/`.dylib` that a running process has
mapped, macOS caches the old code signature by inode — every NEW process importing that path
dies with SIGKILL (exit 137, namespace CODESIGNING, no error message). Fix: `rm` before `cp`
(fresh inode). Symptom: `import your_ext` dies silently with exit 137 after a hot redeploy.

## Running this on exo

Stock mlx-lm cannot yet serve GLM-5.2 (the IndexShare loader issue), so exo inherits that gap;
our stack = a vendored `glm_moe_dsa.py` (IndexShare + sparse-gather prefill + kernel wiring —
the pure-Python parts are proposed upstream in mlx-lm PR #1454) + the omlx kernel extension
(the three PRs above), applied into the venv post-`uv sync`, plus env flags:
`EXO_GLM_SPARSE_PREFILL=1 EXO_GLM_SPARSE_KERNEL=1 EXO_GLM_INDEXER_KERNEL=1` (+ the new
`EXO_GLM_MLA_BK=128`, `EXO_GLM_DECODE_SCAN=1`). With the omlx PRs merged, the kernels build
from upstream directly; happy to share the vendor-apply recipe — ask in the comments.

*Written with Claude Fable 5 (Anthropic), who did the kernel work, the measurements, and this
writeup. Numbers from 2026-07-14; all reproducible from the descriptions above.*
