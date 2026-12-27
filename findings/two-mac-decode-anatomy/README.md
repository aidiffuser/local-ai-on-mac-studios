# Two Macs, one model: why the GPUs kept waiting

## In plain words

**The problem.** Two Mac Studios wrote one answer together, but their graphics chips (GPUs) kept running out of work. With the biggest model and a long conversation the GPU was busy only 68 % of the time. There were two reasons. The main processor handed over the work in some 230 small parcels a token. And after every token it stood still until both Macs had agreed whether a new request had come in.

**What we did.** Now the parcels are larger while the model writes, and the agreement is read one token later.

**What it brought.** The first change made writing 5 to 18 % faster, the second another 10 to 24 %. The answers stayed the same.

- Published on 25 September 2026 as [a gist](https://gist.github.com/aidiffuser/773f0aea27987d5c5e3a80531a2aae0b).

## What has changed since

Checked on 27 December 2026.

- **MLX has the first fix now, in another form.** Instead of our pull request [#4562](https://github.com/ml-explore/mlx/pull/4562) (closed on 8 October 2026) it got a general way to change settings while a program runs: [#4647](https://github.com/ml-explore/mlx/pull/4647), since v0.32.5. Put `with mx.config.scoped_update(MLX_MAX_OPS_PER_BUFFER=150, MLX_MAX_MB_PER_BUFFER=5000):` around the decode step.
- **Measured again on 7 October,** the first fix brought more than in the table below: over 14 % for GLM-5.3-Flash and over 10 % for MiMo-V2.6-Pro on two M3 Ultra. Which limits are best depends on the model and on the number of Macs ([all tables](https://github.com/ml-explore/mlx/pull/4562#issuecomment-6036440099)).
- **The second fix is still only an offer.** [#2317](https://github.com/exo-explore/exo/pull/2317) is open without an answer, and exo's main branch still waits for the agreement before every token.
- **The "50 MB" are not megabytes.** MLX's limit does not count bytes ([its maintainer](https://github.com/ml-explore/mlx/issues/4521#issuecomment-5949792521)) but array elements ([source](https://github.com/ml-explore/mlx/blob/v0.32.0/mlx/backend/metal/device.cpp#L348)).

---

*What follows is the gist, word for word.*

# Where a decode token's time goes on a two-Mac tensor-parallel cluster

Two Mac Studio M3 Ultra (512 GB each), tensor-parallel (TP-2) over Thunderbolt 5 RDMA (JACCL), running [exo](https://github.com/exo-explore/exo) with MLX. Models: GLM-5.3 (744B, 4-bit), GLM-5.3-Flash (6-bit), DeepSeek-V4-Flash and MiMo-V2.6-Pro (mxfp4 experts). Two host-side fixes, both in how the CPU feeds the GPU and neither in a kernel, gave **+10–24% decode on every model**, with prefill and output unchanged.

## Method: time the host, per phase, per token

Every decode token's wall-clock time on the runner's main thread splits into:

| phase | what the host is doing |
|---|---|
| forward | Python builds the next token's lazy graph |
| encode | `mx.async_eval`: MLX encodes Metal command buffers, **and blocks whenever 10 are in flight** |
| wait | `mx.eval` of the previous token, i.e. waiting for the GPU |
| loop | everything between steps (exo's scheduler, chunk sending, rank agreement) |

The telling number was **wait ≈ 0.02 ms on every model**: the host was never a full token ahead of the GPU. mlx-lm's batch generator is built to keep one token queued ahead, so something kept collapsing that pipeline. Instruments' Metal System Trace (GPU intervals plus CPU samples during GPU idle) showed where.

## Finding 1: weights count toward Metal's command-buffer budget

MLX commits a command buffer after 50 ops or 50 MB of distinct inputs (M3 Ultra defaults), and weights count toward the MB budget. A batch-1 decode step of a big MoE commits after nearly every expert matmul: **~231 command buffers per GLM-5.3 token**. MLX allows only 10 in flight, which is ~2.5 ms of GPU lookahead, so the GPU ran dry whenever the host fell behind (68% busy at 123k context).

Raising the limits for the whole process fixed decode but made a 30k prefill hold **+88 GB instead of +8 GB**, because in-flight buffers keep their intermediates alive. So we raise them **only around decode steps** (150 ops / 5000 MB), which needed a runtime setter in MLX ([ml-explore/mlx#4562](https://github.com/ml-explore/mlx/pull/4562)):

| model (TP-2) | context | decode, default → decode-only limits |
|---|---|---|
| GLM-5.3 744B 4-bit | 123k | 15.4 → 18.1 tok/s (+17.5%) |
| GLM-5.3-Flash 6-bit | 100k | 22.3 → 23.8 |
| DeepSeek-V4-Flash | 100k | 26.2 → 27.7 |
| MiMo-V2.6-Pro | 33k | 21.2 → 22.2 |

## Finding 2: a per-step rank agreement stalled every token

After finding 1, the probe showed **7.6 ms of every 34 ms GLM-5.3-Flash token in "loop"**. That turned out to be one call: the per-step all-gather in which the ranks agree on new requests and cancellations, read back immediately with `.tolist()`.

JACCL runs every collective on MLX's single default CPU stream, in submission order. That gather therefore sits behind the in-flight token's all-reduces, and reading it waits out the whole token's GPU work. Only then does the host start building the next token, and the GPU idles meanwhile.

The fix: finish the previous step's gather, which is already complete by then, and start this step's without waiting. The collectives are submitted in the same order on every rank as before, and new requests are admitted one token (~30 ms) later ([exo-explore/exo#2317](https://github.com/exo-explore/exo/pull/2317)).

| model (TP-2) | context | decode, waited → overlapped |
|---|---|---|
| GLM-5.3-Flash 6-bit | 30k | 25.1 → 29.5 tok/s (+17.5%) |
| | 90k | 24.0 → 28.1 (+17.1%) |
| DeepSeek-V4-Flash | 26k | 29.3 → 36.4 (+24.2%) |
| MiMo-V2.6-Pro | 65k | 22.0 → 24.1 (+9.5%) |
| GLM-5.3 744B 4-bit | 58k | 16.8 → 18.8 (+11.9%) |

- **Gain scales with per-token GPU time.** The fixed stall is a bigger share of a fast token, so the fastest model gains most: DeepSeek-V4-Flash, at ~26 ms per token, gains 24%.
- **Correctness:** output at temperature 0 was byte-identical with the overlap off and on, at every depth tested, and prefill was unchanged.

## Pitfalls we hit on the way

- **Time step-to-step, not the step call.** Once decode steps queue a whole token's GPU work and return early, a timer around the step call alone overstates throughput. Our log read 32 tok/s while producing 22. The fix is to measure from one step's start to the next.
- **A host stall isn't GPU idle.** After finding 2, MiMo's encode phase grew from 25 to 34.5 ms. That looked like a new bottleneck: MLX's 10-buffer in-flight cap. But while the host blocks there, the GPU has 10 buffers queued. The encode time grew only because the host now arrives earlier. Only a GPU trace tells you whether the GPU actually starves.
- **Collectives are ordered by submission alone.** Any change to *when* ranks exchange data must keep *what* they exchange, and in what order, identical on every rank. We kept the exchange points exactly where they were and moved only the read.

## What's left

- **Where the host stands:** on the current build it spends 4–6 ms per token building the next graph in Python, then blocks on the 10-buffer window, and the GPU is mostly fed.
- **The next measurement:** GPU busy % per model on this build. If the GPU is ≥95% busy, what's left is on the GPU side: MoE matmul efficiency at batch 1 and all-reduce latency, not host overhead.

Co-authored with Claude Opus 5.5
