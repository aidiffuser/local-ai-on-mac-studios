# DeepSeek-V4-Flash: making long texts usable on two Macs

## In plain words

**The problem.** DeepSeek-V4-Flash ran on our two Macs, but was hardly usable with long texts. Reading 128,000 tokens took 18 minutes and 99 GB of extra memory on each Mac, and writing slowed down the longer a text or an answer got.

**What we did.** We found four causes in one day. Three were work done for nothing: two huge tables that were filled and thrown away at once, and attention to parts of the text that were not meant to count. The fourth was a list inside MLX that grew with every token and was searched from the start each time.

**What it brought.** The same text is read four times as fast (124 → 510 tok/s) with about 24 GB. Writing stays at 26 to 31 tok/s instead of falling to 10 or 18. And the model still found every fact we had hidden, in texts of up to 256,000 tokens.

- Measured and published on 1 August 2026 as [a gist](https://gist.github.com/aidiffuser/fef1890680e4eed60d3902511b02a696).

## What has changed since

Checked on 27 December 2026.

- **It writes faster now:** 36.4 tok/s with 26,000 tokens of context, thanks to [two later fixes](../two-mac-decode-anatomy/) for two Macs.
- **A credit was missing, and is there now.** Both Metal kernels are adapted from oMLX's kernels for GLM-5.2 ([#1984](https://github.com/jundot/omlx/pull/1984), Apache-2.0), and the drafter follows oMLX's closely. The text did not say so, and our reply under the gist said the opposite. Both were corrected on 27 December 2026.
- **One guess was wrong.** The growing list (cause 3) is not what crashes long answers in [mlx-lm#1332](https://github.com/ml-explore/mlx-lm/issues/1332). Every written token left one small buffer per layer behind, and after about 11,500 tokens Metal's limit of 499,000 was reached. The one-line cure is in [mlx-lm#1662](https://github.com/ml-explore/mlx-lm/issues/1662).
- **Where the links lead today.** mlx-lm closed [#1189](https://github.com/ml-explore/mlx-lm/pull/1189), the model code used here, without merging it. It has DeepSeek-V4.1 by now, but no V4 ([#1797](https://github.com/ml-explore/mlx-lm/pull/1797) is open). MLX keeps its growing list and advises what this text does: pass changing numbers as arrays ([mlx#3964](https://github.com/ml-explore/mlx/issues/3964)). The oMLX pull requests for these kernels and the "sibling files" with profile data were never published.
- **From the comments under the gist:** the model's own drafter, built after oMLX's, came on top later and took code from 28.6 to 39.5 tok/s. In chats of about 96,000 tokens it could be slower than no drafter at all and took much more memory, so we switched it off again the same day. With the next model drafts pay in long chats too: [drafts that never change a word](../deepseek-v41-drafting/).

---

*What follows is the gist, word for word.*


# DeepSeek-V4-Flash-0731 on a 2× Mac Studio MLX cluster: a one-day performance campaign

Setup: 2× Mac Studio (512 GB), tensor-parallel over Thunderbolt RDMA, MLX +
mlx-lm's open `deepseek_v4` PR (#1189). Local conversion of the official
fp8/fp4 release: routed experts **losslessly reinterpreted** as mxfp4 (the
released fp4 bits, re-packed), everything else affine-8 gs64 → 155 GB.
All needle-recall checks are 5 needles at spread depths, temp 0.

**Credit** (added on 27 December 2026): both Metal kernels described here, the fused
indexer scorer and the sparse gather attention, are adapted from oMLX's kernels for
GLM-5.2 ([jundot/omlx#1984](https://github.com/jundot/omlx/pull/1984), Apache-2.0).

## Morning: the stock baseline was not usable at long context

| metric | stock |
|---|---|
| prefill @64k | 191 tok/s (5.6 min) |
| prefill @128k | 124 tok/s (18.4 min) |
| prefill transient @128k | **+99 GB** per node |
| decode @64k ctx | ~10 tok/s |
| decode vs generated tokens | 29 → 18 by 6k generated, linear decay |
| recall | 5/5 (the model itself is excellent) |

256k cold prefill would have crossed our memory ceiling; 512k was unthinkable.

## The four root causes (each with a one-day fix)

**1. The indexer scorer materializes [B, S, H, T].** The einsum-relu-reduce
chain builds a [1, 4096, 64, pool] bf16 tensor per layer per chunk (~17
GB/layer at 128k). Fixed with a steel-GEMM fused scorer (serial head loop,
fp32 accumulate in registers, per-head storage rounding to match the
reference's tie structure — see the omlx PR).

**2. The top-k membership mask broadcasts [B, S, 512, T].** A boolean
broadcast-compare of ~34 GB/layer @64k, reduced away immediately. Fixed with
`mx.put_along_axis` scatter — identical mask, 2 MB. (This one is pure MLX
and applies to any deepseek_v4 user: see the PR #1189 comment.)

**3. Decode decays because of the compile cache, not the model.** The rope
helpers receive the KV offset as a python int; `mx.compile` keys constants
into its cache, so every generated token appends an entry and lookup is a
linear memcmp scan — `sample` profiles show it growing 12% → 29% of decode
wall. Passing a 0-d `mx.array` (a traced input) makes decode ruler-flat and
is byte-identical. Likely the cause of mlx-lm#1332's unbounded memory too.

**4. Prefill attention was dense over the whole pool.** The selection mask
carved out each query's 512+128 attended columns, but SDPA still computed
all of them. Fixed by porting the sparse-MLA gather kernel with visibility
**encoded in the index list**: per query, its 128 sliding-window slots + its
causally-visible top-512 pool rows, sentinel-padded and sorted (valid slots
lead tile 0). Sinks fold into the online softmax by seeding the running
max/denominator. No causality logic in the kernel at all.

## Evening: the same machine, the same model

| metric | stock (9 AM) | final (evening) |
|---|---|---|
| prefill @64k | 191 | **542 tok/s** |
| prefill @128k | 124 | **510 tok/s** |
| prefill @256k | — | **366 tok/s** |
| prefill transient @128k | +99 GB | **~24 GB** |
| decode @64–256k ctx | ~10 | **~26–29, flat** |
| decode @6k generated | 17.7, decaying | **~31, flat** |
| recall (all depths to 256k) | 5/5 | **5/5** |

For scale: on the same cluster, GLM-5.2 (with our previously-published
kernel stack) prefills 130k at ~227 tok/s — V4-Flash now clears it by ~2.2×
at comparable context, decodes ~1.8× faster after long prefills, and holds
context at ~6.6 KB/token (1M ≈ 7 GB of KV).

## Honest edges

- 512k+ *cold* prefill still exceeds our per-node transient budget beside a
  resident second model (~68 GB @256k and superlinear) — the remaining
  allocator hunt is indexer/pool-side, not attention.
- The fused paths are fp32-exact-class vs the reference (1–2 bf16 ulp,
  deterministic), not bitwise — same acceptance bar we used for the GLM
  kernel stack, validated by recall at every depth.
- Two of our four fixes were measurement-driven reversals of first
  hypotheses; the profile data (in this gist's sibling files) matters more
  than the narrative.

Related: our GLM-5.2 indexer/sparse kernel notes (previous gists), omlx PRs
(sinks + PE-less sparse-MLA, 64-head scorer), mlx-lm PR #1189 comment, and
the CompilerCache issue on ml-explore/mlx.

Co-authored with Claude Fable 5 (Anthropic)
