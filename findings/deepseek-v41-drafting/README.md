# Drafts that never change a word: DeepSeek-V4.1-Flash on one M5 Ultra and on two M3 Ultra

## In plain words

You know the friend who finishes your sentences? The friend guesses your next five words, and you nod at the right ones. At the first wrong one you say your own word, and the guessing goes on from there. Nodding is quicker than talking, so you are done sooner. And it is still your story: nothing gets said that you would not have said yourself.

DeepSeek-V4.1 brings such a friend along, a small model called the **drafter**. It guesses five tokens ahead, and the big model checks them in one go. Checking five takes about as long as writing two, because the slow part is fetching the big model's weights from memory, and most of that is done once for all of them. When the big model rolls dice for a word, the drafter is shown the same dice. People call all this speculative decoding.

So a bad guess costs a moment and never a word. We wrote 363 answers both ways, with the friend and without. Not one word was different.

**What it brings.** One M5 Ultra writes 89 tokens a second instead of 51, two M3 Ultra together 82 instead of 48. Code gains most, above all a file that comes back with a few changes, because it is easy to guess. Stories gain least, because a good story is not.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="img/one_chat_dark.svg">
    <img src="img/one_chat.svg" width="600" alt="Bar chart: tokens a second with drafts, on one M5 Ultra and on two M3 Ultra. All 24 questions: 89 and 82. Small edits to a file: 140 and 127. New code: 116 and 103. Lists and tables: 87 and 78. Dutch and Spanish: 83 and 72. Thinking: 81 and 76. Stories and letters: 67 and 60. Without drafts it is 48 to 51 for all of them.">
  </picture>
</p>

**Two chats at once** gain as well. They share every check, and the one that is easier to guess gains more. The other one can lose a little: on the two M3 Ultra a chat that thinks fell from 40 to 36 beside one that writes code, while the code rose from 40 to 66.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="img/two_chats_dark.svg">
    <img src="img/two_chats.svg" width="600" alt="Bar chart: two chats at once, tokens a second of each with drafts. Without drafts each has 40 to 41. On one M5 Ultra: two that think 48 and 64, one that tells and one that explains 48 and 51, two that write code 67 and 72, one that writes code 70 beside one that thinks 41. On two M3 Ultra, in the same order: 42 and 59, 43 and 46, 53 and 63, 66 and 36.">
  </picture>
</p>

**What it costs.** 8.6 GB more memory in every Mac. And it has an end: the M5 Ultra drafts for up to three chats at once, the two M3 Ultra for two. If more of them write, all are written as before.

**Who had it before us.** [oMLX](https://github.com/jundot/omlx), [TensorFold](https://github.com/ashhart/TensorFold) and [mlx-serve](https://github.com/ddalcu/mlx-serve) drafted with this model before we did, for several chats at once too, and oMLX and mlx-serve also across two Macs. You can download all three. What came from whom is told further down. The ideas are older still, and research has described them: choosing the most promising guesses across several requests in [TETRIS](https://aclanthology.org/2025.acl-long.1598/) (2025), and drawing the guesses with the big model's own random numbers in [Coupling without Communication and Drafter-Invariant Speculative Decoding](https://arxiv.org/abs/2408.07978) (2024).

- Measured on 25 and 26 December 2026, published on 27 December 2026 as [a gist](https://gist.github.com/aidiffuser/67c7658511a6b9d641e374058ab7522f).
- *Plain* is writing without drafts, *the pair* is the two M3 Ultra that work as one.

## In this folder

- [code/](code/): the write-up's Python as small programs with a toy model (no GPU needed), a test that finds mistakes planted on purpose, and the Metal kernel.
- [data/](data/): every measurement behind the speed tables, as CSV files.
- [tools/](tools/): the scripts we measured with, for OpenAI-compatible servers, and the one that makes the tables from the data.

Below is the whole write-up, for those who want to know how it works or to build it.

---

*What follows is the gist, word for word. New are only the links into this folder, the line behind each code block, and one addition in square brackets.*

# Drafting for DeepSeek-V4.1-Flash-1214 on Apple silicon that never changes a word

One Mac Studio M5 Ultra (512 GB), and a pair of Mac Studio M3 Ultra (512 GB each, tensor-parallel, RDMA over two Thunderbolt 5 cables), running a private fork of [exo](https://github.com/exo-explore/exo) with [MLX](https://github.com/ml-explore/mlx). The release ships a small drafter of its own (DSpark, `mtp.0` to `mtp.2`): three layers that propose the next five tokens in one pass. The big model checks them in one step and keeps only the tokens it would have written itself.

**Over 24 made-up questions the M5 Ultra goes from 51 to 89 tok/s and the pair from 48 to 82 (fairly counted from 49, see below). Two chats at once share one check: when both think, 40 tok/s each become 48 and 64 on the M5 Ultra, 42 and 59 on the pair. Every answer is word for word the one plain writing gives**, greedy or sampled, up to the end of the 1,048,576-token window. Random keys and stored conversations come out the same too, bit for bit. "The same" always means: as plain writing by the same build on the same machine.

| one chat, tok/s: plain → now | M5 Ultra | two M3 Ultra |
|---|---|---|
| **all 24 questions** | 50.7 → **88.8** | 48.2 → **81.7** |
| a file returned with small changes (2) | 51.4 → 139.7 | 48.9 → 127.2 |
| new code (6) | 50.6 → 115.5 | 48.1 → 102.6 |
| lists and tables (3) | 50.6 → 86.5 | 48.2 → 78.4 |
| Dutch and Spanish (2) | 50.9 → 82.5 | 48.4 → 72.3 |
| thinking (7) | 50.6 → 80.5 | 48.1 → 75.9 |
| stories, letters, explaining (4) | 50.9 → 66.9 | 48.8 → 60.1 |
| a 300,000-token chat: greedy / temperature 1 | 48.6 → 77.8 / 71.8 | 43.9 → 66.3 / 74.2 |
| a 1,047,700-token chat, the same | 45.5 → 69.1 / 75.2 | 38.4 → 56.3 / 54.4 |

| two chats at once, tok/s of each: plain → now | M5 Ultra | two M3 Ultra |
|---|---|---|
| both think | 40/41 → 48/64 | 40/40 → 42/59 |
| both tell or explain | 41/41 → 48/51 | 40/40 → 43/46 |
| both write code | 40/40 → 67/72 | 40/40 → 53/63 |
| code beside thinking | 40/40 → 70/41 | 40/40 → 66/36 |
| both think behind 150,000 tokens | 39/39 → 47/62 | 36/36 → 41/51 |
| both write code behind 150,000 | 39/39 → 62/64 | 36/36 → 49/59 |

Three at once, M5 Ultra only: 34 each → 36/51/35 when all think, 33 each → 41/46/45 when all write code, 33 each → 49/32/33 for code, a story and thinking.

- **How it was measured.** On 26 December 2026, streamed through the server, tokens over the time from the first piece to the last. [The 24 questions](tools/one_chat.py) (8 greedy, 16 sampled, about 20,000 tokens a machine) run twice on one start of the server: as they are, and asking for log-probabilities, which we never draft. The long chats are single answers of 1,000 tokens and scatter more; the last 160 of the longest lie beyond the window and are written plainly. [Several chats](tools/several_chats.py) count while all of them write. The M5 Ultra was cool (`notifyutil -g com.apple.system.thermalpressurelevel` says 0); an hour of hard work costs it about 5 %, enough to hide a gain. One of the four stories-and-letters questions has a repetition penalty and is never drafted (the others: 70.0 and 61.9). The M5 Ultra's lines behind 150,000 tokens come from Blackfrost's DERISKED build of the same model, all others from the release; the two write about equally fast (90.8 and 91.6 tok/s on average over the same seven questions).
- **The pair's plain figures are a little low.** Log-probabilities cost it 0.5 to 1 ms a token. Without them it writes 49.2 tok/s, so its gain over all questions is about 66 %, not 69. The M5 Ultra shows no such difference.
- **What was compared.** [125 answers on the M5 Ultra and 238 on the pair](data/README.md) with their plain twins: `max_tokens` at every place of a round, stop strings, tool calls, pictures, chats of four turns, two to four chats that come, go and hang up. 0 differ. About 1,400 times a chat's round was written once more plainly inside the server: the same bits in scores, keys and caches.

**The limits, up front.** The pair drafts up to two chats at once, the M5 Ultra three; more write plainly. So does every request for log-probabilities or with penalties, and whoever writes beside it. A chat that is hard to guess can end a little below its plain speed beside an easier one. Every Mac holds 8.6 GB more. Stories gain least.

**By a public recipe** ([LazyLocalLLM's benchmarks](https://github.com/LazyLocalLLM/m5-ultra-512-benchmarks), findings 82 to 90, with prompts of our own) the version before this one wrote mixed text at temperature 1 at 72.8 / 77.5 / 70.4 tok/s on the M5 Ultra behind 4K / 32K / 128K (the last from a cool Mac). Their pages show other engines at 60 to 86 with such text on the same kind of Mac, so we are in the field, not ahead of it.

**Much of this was public before us, and we read up on it before we built ours.** [oMLX](https://github.com/jundot/omlx/blob/2ee9be3a566fa9cdcacc961bb35ba8804640fe3e/omlx/patches/deepseek_v4/verify_qmv.py) has checked DeepSeek's drafts since August with rows that share the reading of a weight and keep the one-row order. [TensorFold](https://github.com/ashhart/TensorFold) does that for the experts ([#2983](https://github.com/ashhart/TensorFold/pull/2983)), draws drafts and answer with the same keys, goes by fixed prices without a clock, queues its next pass behind the check ([#3405](https://github.com/ashhart/TensorFold/pull/3405)) and tests that drafted answers are the plain ones. [mlx-serve](https://github.com/ddalcu/mlx-serve) has a several-row twin of MLX's one-row product. [Added later the same day: all three also check the drafts of several chats together (oMLX [#5154](https://github.com/jundot/omlx/pull/5154), TensorFold [#1720](https://github.com/ashhart/TensorFold/pull/1720), mlx-serve [#1041](https://github.com/ddalcu/mlx-serve/pull/1041)), and oMLX ([#4732](https://github.com/jundot/omlx/pull/4732)) and mlx-serve ([#1070](https://github.com/ddalcu/mlx-serve/pull/1070), 88 tok/s on two M3 Ultra in its own test) draft across two Macs.] What we add: one build with all of it, on two Macs and with several chats in one check, compared bit for bit to the end of the window; what each part brings; and the traps we fell into.

## One round

*Decided token*: drawn, but neither handed out nor in the cache. *Pass*: one run of the drafter, five drafts. *Check*: one step of the big model over the decided token and k drafts, a *row* each. *Round*: a pass and a check. Several chats: a pass each, one check for all.

Every row draws its own next token, exactly as plain writing would there. A draft is right if it equals the token drawn in the row before it. The decided token and the right drafts go out, and the token drawn behind them is the next decided one. The big model's own draw decides, so the drafter can cost time, never a word, **if every row of a check has the bits of a plain step**.

| ms, live, short chats | plain step | round of 2 rows | 3 | 4 | 5 | 6 | 7 | 8 | tokens a round |
|---|---|---|---|---|---|---|---|---|---|
| M5 Ultra, one chat | 19.7 | 26.8 | 30.2 | 33.5 | 37.0 | 40.5 | | | 2.97 |
| M5 Ultra, two chats | 24.8 | | 32.6 | 35.9 | 39.2 | 42.5 | 46.4 | 50.7 | 4.8 for both |
| pair, one chat | 20.3 | 28.9 | 32.4 | 36.5 | 39.6 | 44.3 | | | 3.03 |
| pair, two chats | 25.1 | | 35.5 | 39.5 | 42.9 | 48.1 | 54.1 | 59.4 | 5.0 for both |

(The server's loop adds about 1 to 2 ms a round.)

## What each part brought

| part | measured |
|---|---|
| **In the check, compared bit for bit** | |
| rows that read every weight once for all of them | at 300,000 tokens a further row costs 4.3 to 4.7 ms, not 6.7 to 9.3 (M5 Ultra), 4.1 to 4.8, not 6.7 to 12 (one M3 Ultra) |
| one search in the conversation for all rows (M5 Ultra) | rounds 3.5 % faster at 41,000 tokens, 6.3 at 300,000, 9.3 at 500,000 (a bench) |
| two layers before the drafts are known | 0.4 to 2.0 ms a round (M5 Ultra) |
| **In the drafts, which can cost time but never a word** | |
| the same dice for drafter and model | the first draft is right in 0.77 (M5 Ultra) and 0.79 (M3 Ultra) of the rounds, not 0.71; reckoned, 4 to 8 % |
| how sure a draft is, judged by these dice, and a nudge | reckoned, 3.1 to 3.3 % (M5 Ultra), 2.2 to 2.6 % (pair) |
| a rule by chances and fixed prices, with rests | reckoned, 4 to 9 % over the best fixed number of drafts |
| prices of today's rounds, not of old ones (pair) | with judged drafts from the first word on, 0.3 % of the tokens are written plainly, not 12.3 |
| a pass that reads every weight once, about 1 GB and not 3.5 | 4.3 → 3.3 ms (M5 Ultra), 6.9 → 4.4 (M3 Ultra) |
| the next pass queued behind the check | 1.1 to 1.3 ms a round alone, 0.5 to 0.7 beside the faster pass (M5 Ultra) |

("Reckoned": by replay of 24 recorded answers. For two chats it was too kind to stories: 43 % promised on the M5 Ultra, 22 live. Our first version wrote the 24 questions at 79.4 and 68.8 tok/s, the second at 85.0 and 75.2.)

**Three things to take from this note:** share the *reading* of weights between rows, whoever they belong to, never an addition. Draw every row by itself with the key plain writing would have there, and give the drafter the same keys. Never let the GPU wait for the host to look at a result.

---

The rest is for those who want to build it. Our fork is private, so the pieces are written out here. [The Python blocks run as they are](code/README.md): on a processor, with a toy model, they give the words, keys and caches of plain writing. [The Metal block](code/rows_metal.py) gives the bits of MLX's one-row product on an M3 Ultra (0 of 1.5 million results of 1 to 8 rows differ); on the M5 Ultra this short form was not run.

## Rows that keep the bits of a plain step

**Why batching alone is not enough.** A sum's last bits depend on the order of its additions. Newer MLX has a fast kernel for a few rows (`qmv_wide`) that also reads each weight once, but it adds in another order than the one-row kernel, so a row's bits depend on how many rows stand beside it (on ordinary inputs about one result in 10,000 changes). This model rounds its activations to FP8 all the time, which makes a last bit large, and now and then a row then picks another expert. Our pair's older MLX takes a few rows one by one: exact, but every row reads every weight again.

**What works:** the one-row kernel's statements for every row, with nothing shared but the reading and unpacking.

```metal
// N rows through one 8-bit matrix (E4M3 codes, none of them NaN; a power of two for every 32), each with the bits it has alone.
// x: bfloat [N, K]   w: uchar [OUT, K]   s: uchar [OUT, K / 32]   y: bfloat [N, OUT]
// For mx.fast.metal_kernel: the three functions are the header, the rest is the body; grid (32 * OUT, 1, 1), threadgroup (32, 1, 1).
inline float times(float a, float b) { return a * b; }      // a function of its own: see the traps
inline float fp8(uchar c) { return 256.0f * float(as_type<half>(ushort(((c & 127) << 7) | ((c & 128) << 8)))); }
inline float power_of_two(uchar e) { return as_type<float>(uint(e) << 23); }

    const uint o = threadgroup_position_in_grid.x;          // one SIMD group makes output o of all rows
    const uint lane = thread_index_in_simdgroup;
    float sums[N];
    for (uint n = 0; n < N; ++n) sums[n] = 0.0f;
    for (uint k = 8 * lane; k < K; k += 256) {              // as the one-row kernel: 8 inputs a lane of every 256
        float weight[8];                                    // read and unpacked once ...
        for (uint i = 0; i < 8; ++i) weight[i] = fp8(w[o * K + k + i]);
        const float scale = power_of_two(s[(o * K + k) / 32]);
        for (uint n = 0; n < N; ++n) {                      // ... then every row, in the one-row order
            float part = 0.0f;
            for (uint i = 0; i < 8; ++i) part += float(x[n * K + k + i]) * weight[i];
            sums[n] += times(scale, part);
        }
    }
    for (uint n = 0; n < N; ++n) {
        const float sum = simd_sum(sums[n]);
        if (lane == 0) y[n * OUT + o] = bfloat(sum);
    }
```

*In this folder: [code/rows.metal](code/rows.metal), and its launch [code/rows_metal.py](code/rows_metal.py). It follows MLX's own kernel (MIT, see the [NOTICE](../../NOTICE)).*

This shows the idea, not our fastest layout. Copy the one-row kernel that your MLX takes: here `fp_qmv_fast`, in newer MLX for 8-bit weights where the inputs are a multiple of 256 (our older build: 512), else `fp_qmv` (4 inputs of every 128). An FP8-rounded activation times a 4- or 8-bit weight is exact in float32, so only the order of the additions counts. Float32 matrices (router, stream mixes) need MLX's chains of fused multiply-adds written out.

**Experts.** A threadgroup starts for every pick and finds the others of its expert by itself. The first one serves up to four rows (six in one chat's check on the M5 Ultra), the rest go home at once. Neighbouring tokens share experts: 1 / 2 / 4 / 8 rows need 6 / 10.1 / 16.9 / 27.3 different ones a layer.

**One conversation as rows.** Row r is the conversation r tokens further on. What only grows (the compressed rows and index keys of four layers) is one store for all rows: their entries go in with one append, and a row reads up to its own place. What gets overwritten (window rings, compressor states) is a new array for every row. So the view of the last row that counts *is* plain writing's cache: keeping n rows means taking it and cutting the stores, throwing a check away means cutting them back.

**Slices.** Hand the graph over with `mx.async_eval` in front of layers 2, 8, 16, 24 and 32 while the host builds the rest (3 rows 35.1 → 29.5 ms on the M5 Ultra). Hand over values that hang on everything before them, never a cache buffer: a slice of a living store makes MLX copy the whole store at the next append.

## One search for all rows

In four layers a token looks through all index keys of the conversation for the 512 best, with 32 heads. The rows of a check ask the same keys, yet each asked alone: at 400,000 tokens 3.8 GB for six rows.

On the M3 Ultra one matrix product for the heads of all rows is exact (a million keys, 3 rows: 4.9 → 2.2 ms). On the M5 Ultra it is not: beyond 64 heads MLX takes another kernel, and on hostile inputs 0.013 % of the scores differ (on ordinary ones none). So our kernel adds in the order of MLX's product for one token. We found it by trying seven orders on tokens whose second half takes back what the first half gave: one gives MLX's bits every time, each of the others is wrong in 81 to 90 % of the values.

```text
one key, the 32 heads of one token (MLX 0.32.5-dev on an M5, gemm_thin_nax):
  first  = dims 0 to 63, 16 at a time with matmul2d (16 heads x 32 keys x 16 dims, relaxed), added up in float32
  second = dims 64 to 127, the same
  score  = bfloat16(first + second)                      # MLX's product
  part   = bfloat16(max(score, 0) * the head's weight)   # its next three operations
  total  = bfloat16(simd_sum(part))                      # head h on lane h of a SIMD group
```

`matmul2d` gave an element the same bits wherever it stood in the instruction. So one SIMD group takes 32 keys, makes the product of one row after the other with them in registers, and goes on to the totals; the keys come from memory once. Behind a row's own reach the total is -inf. With the queries, the stores' new entries and the experts shared among all rows too, a round of 2 / 4 / 6 rows gets 1.0 / 1.9 / 4.2 ms shorter at 300,000 tokens.

## The same dice, and what they say of a draft

A sampled request draws with a random key of its own, and every draw moves the key on by one split, whatever the row holds. So the keys of the next check's rows are known before the pass, and draft j can be drawn with the key of row j. Where several tokens are likely, both then fall on the same one more often ([Daliri et al., 2024](https://arxiv.org/abs/2408.07978), "drafter-invariant speculative decoding").

The dice tell more. The rule further down needs the chance that a draft is right; the release's confidence head gives an average over all dice. But a draft that won its draw by a mile is mostly right even where the head doubts, and a close one is a coin. With both, 73.3 % of the drafts were right instead of 70.7 (live, M5 Ultra, the same words).

```python
import mlx.core as mx

def draw(scores, key):
    """The next token of one row [1, V]. The key moves on by the same split, whatever the row holds.
    (Temperature, min-p and so on go in here, and in draft.)"""
    key, now = mx.random.split(key)
    return mx.random.categorical(scores - mx.logsumexp(scores, axis=-1, keepdims=True), key=now), key

def draw_rows(scores, key):
    """The next token of every row of a check, scores [rows, V]: one draw a row, never one for all."""
    tokens, keys = [], []
    for row in mx.split(scores, scores.shape[0]):
        token, key = draw(row, key)
        tokens.append(token)
        keys.append(key)                        # what plain writing would hold after this row
    return mx.concatenate(tokens), mx.stack(keys)

def draft(scores, key, nudge=True):
    """A draft for one row [1, V], and x: how clearly its random number speaks for it. For an MLX that draws one row
    with one number along the running sum. Without the nudge it is draw's own token."""
    key, now = mx.random.split(key)
    shares = mx.exp(scores[0] - scores.max())
    before, whole = mx.cumsum(shares, inclusive=False), shares.sum()
    number, known = mx.random.uniform(shape=(1,), key=now), 0.04 if nudge else 0.05
    def in_front_of(edge):                      # how likely, if the number is known only up to 4 or 5 % of the whole
        return mx.sigmoid((edge / whole - number) / known)
    held = in_front_of(before + shares) - in_front_of(before)           # ... it falls into each token's stretch
    token = mx.argmax(held, keepdims=True) if nudge else (before <= number * whole).sum(keepdims=True) - 1
    share = mx.clip(held[token] / (in_front_of(whole) - in_front_of(0 * whole)), 1e-4, 1 - 1e-4)
    return token.astype(mx.uint32), mx.log(share / (1 - share)), key

# a, b, c, d a place, for nudged drafts, fitted on 134,001 recorded tokens
LINES = ((-0.914, 0.544, 0.214, 0.052), (-0.957, 0.514, 0.218, 0.043), (-0.962, 0.511, 0.229, 0.042),
         (-0.952, 0.492, 0.241, 0.037), (-0.954, 0.435, 0.237, 0.045))

def draw_drafts(scores_at, decided, key, drafts=5):
    """Draft j is drawn with the key that row j of the next check will use. scores_at(place, token before it):
    the drafter's scores [1, V], and h, its confidence head's number before the sigmoid."""
    tokens, chances = [decided], []
    for place in range(drafts):
        scores, h = scores_at(place, tokens[-1])
        token, x, key = draft(scores, key)
        a, b, c, d = LINES[place]
        tokens.append(token)
        chances.append(mx.sigmoid(a + b * h + (c + d * h) * x))
    return mx.concatenate(tokens[1:]), mx.concatenate(chances)
```

*In this folder: [code/dice.py](code/dice.py), `python3 code/dice.py`.*

- **One draw for all rows gives other words:** other random numbers, and in newer MLX another method. `mx.random.categorical` draws one row `[1, V]` with a single number along the running sum, several rows with Gumbel noise.
- **With Gumbel noise** (our pair's older MLX) x is log(1 + how far the drawn token's sum of score and noise lies above the second one's), with constants of its own. Greedy requests draft the most likely tokens (x: the logit of their own probability) and gain next to nothing.
- **The nudge.** The drafter's shares are not quite the big model's: a number in a narrow stretch beside a wide one falls into the wide one there more often. So we take the token whose stretch most likely holds the number if it is known only roughly (with Gumbel noise: scores 1.2 times as far apart): about 1 % more right drafts in a row on the M5 Ultra, 0.4 % on the pair.
- **Two launches a draft** do instead of the fifteen of mlx-lm's sampler if the request has a min-p: the highest score of every 32 tokens, then one threadgroup that makes random numbers only for the few tokens above the bound. Five drafts 0.52 → 0.16 ms (M5 Ultra), 0.42 → 0.15 (one M3 Ultra).
- Keys one place off are worse than no shared dice, and only the speed shows it. So test: without the nudge, a drafter with the big model's own scores must always be right.

## The round, with the next pass already queued

In our first version the GPU waited for the host twice a round, 2.7 to 3.0 ms on the M5 Ultra: while it counted the right drafts and built the next pass, and while it read the drafts and built the check's first layers. Both waits can go.

```python
WINDOW, EARLY = 128, 2       # rows the drafter looks back on; layers in front of the first store that grows

def write_round(model, chat, decided, key, ahead, run_drafter, how_many):
    """`decided` [1] is drawn, but neither handed out nor in the cache. `ahead`: the drafter's pass behind it, already queued.
    `how_many(chances)`: the rule further down with its prices."""
    # The check's first layers follow the pass at once, for all five drafts.
    rows = chat.next_rows(1 + ahead.tokens.size)            # row r: the conversation r tokens further on
    h = model.through(0, EARLY, model.embed(mx.concatenate([decided, ahead.tokens])), rows)
    mx.async_eval(h)

    drafts, chances = ahead.tokens.tolist(), ahead.chances.tolist()         # first wait
    k = how_many(chances)
    rows.narrow(1 + k)
    h = model.through(EARLY, len(model.layers), h[: 1 + k], rows)
    drawn, keys = draw_rows(model.head(h), key)             # row r has the bits of plain step r
    mx.async_eval(drawn)

    # Nobody has read `drawn` yet: the GPU works out where the drafter goes on.
    right = mx.cumprod((drawn[:k] == ahead.tokens[:k]).astype(mx.int32)).sum()
    decided_next, key_next = mx.take(drawn, right[None]), mx.take(keys, right, axis=0)
    seen = mx.concatenate([chat.memory, rows.seen])         # 128 rows before the check, then all of the check
    memory = mx.take(seen, mx.arange(WINDOW) + right + 1, axis=0)           # the last 128 that count
    ahead_next = run_drafter(memory, decided_next, key_next, chat.length + right + 1)
    mx.async_eval(ahead_next.tokens, ahead_next.chances, memory)

    drawn = drawn.tolist()                                  # second wait
    kept = 1
    while kept <= k and drawn[kept - 1] == drafts[kept - 1]:
        kept += 1
    rows.keep(kept)                                         # plain writing's cache after `kept` tokens
    chat.memory = memory
    return [decided.item(), *drawn[: kept - 1]], decided_next, key_next, ahead_next
```

*In this folder: [code/one_round.py](code/one_round.py), `python3 code/one_round.py`.*

- **The queued pass writes into nothing.** If the answer is over, it is dropped. It needs a full memory of 128 rows, or the sizes of the arrays would hang on the outcome; a shorter conversation waits for the count.
- **The early layers are safe:** a row sees only the rows before it, and these two layers keep nothing but a window ring of the row's own. We always start six rows, so what runs is what the load has compared.
- **Room:** `max_tokens` and the window cap k.
- **The memory** is what entered the big model's layers 37 to 39 at the last 128 tokens: references to arrays that exist anyway. The newest row matters most: the first draft is right 0.04 of the time without any row, 0.68 with one, 0.78 with 128. More than 128 hurt: with 192 it was right in 0.43 of the rounds, not 0.71.

## How many drafts, and when to rest

```python
def how_many(chances, price):
    """How many drafts to check. price[n]: ms of a whole round with n rows, price[1]: of a plain step.
    A table, never a clock."""
    likely, k = 1.0, 0
    for chance in chances:
        likely *= chance                                    # that this draft and all before it are right
        if k and likely < 1.4 * (price[k + 2] - price[k + 1]) / price[1]:
            break
        k += 1
    return k

class Rest:
    """When drafts do not pay: plain writing for a while. A new one for every answer."""
    def __init__(self):
        self.credit = 4.0                                   # tokens
        self.rounds = 0                                     # since the last rest
        self.failed = 0                                     # short tries in a row

    def after_round(self, won):
        """How many tokens to write plainly before the next try; 0: go on drafting.
        won: the round's tokens less plain writing's in its time, right + 1 - price[rows] / price[1]."""
        self.credit = 0.98 * self.credit + won
        self.rounds += 1
        if self.rounds < 6 or self.credit >= 0:
            return 0
        long_try = self.rounds > 12
        rest = 32 if long_try else min(64 << self.failed, 256)
        self.failed = 0 if long_try else self.failed + 1
        self.credit, self.rounds = 0.0, 0
        return rest
```

*In this folder: [code/how_many.py](code/how_many.py), `python3 code/how_many.py`.*

- The prices are constants, a table for each machine and length, so two Macs decide alike. The M5 Ultra's at 300,000 tokens: 20.6 / 31.7 / 36.4 / 40.8 / 46.2 / 51.8 ms for 1 to 6 rows. The factor 1.4 is flat: 1.2 to 1.6 is as good (reckoned).
- **An old table makes it rest too often.** The pair kept its first prices when its rounds became 4 to 6 ms shorter. That hardly changed the number of drafts, but every round looked 0.23 to 0.29 tokens worse than it was, and a story, a description, an essay and a Dutch explanation wrote 72 to 83 % of their tokens plainly. New prices and judged drafts took these four from 48 to 50 tok/s to 58 to 61. The M5 Ultra's table is as old; a new one would bring 0.3 to 0.5 % (reckoned).
- **Every answer has a credit of its own.** Our first rule carried gains over, so after an answer full of code it never rested, and a story ran 5 to 10 % *under* plain writing on the pair. Now a text without a single right draft loses 1 to 2 % (reckoned).

## Two or three chats in one check

A row has the bits it has alone, whoever stands beside it, so the rows of a check need not belong to one chat. A check takes up to eight: every chat's decided token and some drafts of each. The weights see one stack of rows; rings, stores and picks are looked up in the row's own chat, so chats of any lengths mix. Behind the check every chat is alone again: its rows are drawn with its own keys, its right drafts counted, its cache cut to them, its next pass queued.

**Who gets the rows?** The largest sum of tokens would starve the chat that is hard to guess. We make the product of the speeds as large as it goes (networks call that proportional fairness): the next row goes to the chat whose tokens it lifts most against what that chat has had lately, for as long as that is worth the time it costs everybody. A chat may get six rows now and two next time.

```python
from math import sqrt

class Share:
    """The rows of a check for several chats. A new one whenever a chat comes or goes.
    price[n]: ms of a whole round with n rows in all, plain: of a plain step of all these chats."""
    def __init__(self, chats, price, plain):
        self.price, self.plain = price, plain
        self.tokens = [2.5] * chats                         # what each chat has had a round lately
        self.ms = price[min(3 * chats, 8)]                  # how long a round has taken lately

    def rows(self, chances, most=8):
        """How many rows each chat gets: its decided token's, and one a draft. chances[c]: of chat c's drafts."""
        chats = len(chances)
        rows, likely = [1] * chats, [1.0] * chats
        while sum(rows) < most:
            lift = [likely[c] * chances[c][rows[c] - 1] / self.tokens[c] if rows[c] <= len(chances[c]) else -1.0
                    for c in range(chats)]
            best = max(range(chats), key=lift.__getitem__)
            dearer = self.price[sum(rows) + 1] - self.price[sum(rows)]
            if lift[best] < 0 or sum(rows) > chats and lift[best] * self.ms < chats * dearer:
                break                                       # (one draft is always taken)
            likely[best] *= chances[best][rows[best] - 1]
            rows[best] += 1
        return rows

    def won(self, rows, right):
        """After a round, for the group's one Rest: what it brought more than plain steps in its time."""
        ms, chats = self.price[sum(rows)], len(rows)
        self.tokens = [0.97 * lately + 0.03 * (r + 1) for lately, r in zip(self.tokens, right)]
        self.ms = 0.97 * self.ms + 0.03 * ms
        even = chats / sqrt(sum(self.tokens) * sum(1 / each for each in self.tokens))       # 1 if all had as much, else less
        return even * (sum(right) / chats + 1) - ms / self.plain
```

*In this folder: [code/share.py](code/share.py), `python3 code/share.py`.*

- **The early layers** always begin with 4 + 4 or 3 + 3 + 2 rows. If the rule wants 6 + 2, rows begun for nothing are let go and the missing ones run these two layers behind the others.
- **The passes** run side by side (one kernel for both was 0.15 ms slower) and share only the reading of the output matrices: 1.0 ms for a second chat beside the first one's 3.3 (M5 Ultra).
- **A chat that is hard to guess can lose.** Live on the pair, thinking beside code fell from 40 to 36 while the code rose to 66, and in the last run one of two that think from 39.5 to 37.5; on the M5 Ultra a story beside code and thinking from 33.4 to 31.6. A chat without one right draft (a long list of random digits) would fall to about 23 of 40 there beside code. A floor at the plain speed would leave the code about 50 on the pair, not 66 (both reckoned), so there is none.
- **The rest goes by the product too.** At first it went by the mean: a code writer at twice his speed made up for two others at 60 % of theirs, and nobody rested.
- **Four chats get nothing.** Our kernels take eight rows (three buffers a row in the attention, and Metal allows 31), so each would have one draft: -4 to +9 % (reckoned). On the pair a third chat pays only if all write code (live, three that think: 34 each → 33/38/31): a round for three takes 44 ms or more, a plain step 30.
- A newcomer is taken in with a plain step (two Macs: eight); whoever is left alone goes on alone with the very next step.

## Two Macs

Two Macs run the same program side by side, each with its own drafter, and the sums between them are paired only by their order. So nothing may steer the program that only one of them knows: no clock, no free memory, no Python object.

- **One vote at the load,** a sum of ten whole numbers: a digest, its square (two digests are equal exactly if twice the sum of the squares is the square of the sum), "I can draft", and which numbers of rows passed here. The digest covers code files, switches, prices and the model's config. Without the code in it, two Macs that differed in one line both voted yes, and one stood still.
- **Two small sums a round.** Before the check: timed out? (then a step may have read stale data), trouble?, and for every chat rows of memory, position, decided token, five drafts, five chances. After it: timed out?, trouble?, the drawn tokens. Each Mac fills its own line of a float32 table, the other's stays zero, and one `all_sum` on the CPU stream shows both.
- **One more at an answer's first step:** how many rows does your memory hold? If they agree, drafting begins with the first word, not after eight plain steps (60 ms); with several chats it still waits.
- **When something differs,** both see it in the same sum, before anything of the check has gone out. Both throw it away and write plainly until the next load. Only a different number of remembered rows is harmless: 128 plain steps fill both memories.
- We put 17 kinds of faults on one Mac only (another draft, lost rows, a drafter that raises, a slow Mac): 12,000 runs of a toy model in two processes, 500 more over MLX's own ring. They never parted, and every answer was plain writing's.

## Compare at the load, and let a kernel step aside

All of this rests on the order in which MLX and Metal add, and an update may change it. So every load compares on its own GPU, and a number of rows that fails is not served, nor any above it.

1. **Every new kernel alone first** (see the last trap).
2. **Rows made of roundings.** The model's own rows hide a wrong order: their sums nearly always come out without a rounding. So make rows whose second half takes back what the first half gave, in other blocks and other lanes. Only the rounding errors are left, and any other order shows. Our first version took it back in the *same* order, and 48 wrong kernels got through.
3. **Whole steps** behind nine made-up conversations in which something happens between the first two rows: the ring wraps, the search has just as many entries as it picks, a store moves to a larger buffer.
4. **All that is served, as it is served.** Three chats can share the rows in 56 orders. Our load had compared 30, and a fault planted in another one was served. The search kernel takes another path from 200,000 keys on, and there it had seen three rows at most. Now it compares both.
5. **Mistakes on purpose.** If the comparison does not find them, nothing is served.

What fails steps aside: fewer rows, MLX's own search or pass, one chat at a time, or no drafts. A load takes about 24 s longer.

## Traps

- **A product and a running sum in one statement** (`sum += scale * part`) become one fused multiply-add in Metal, another value where the product leaves float32's range. A function of its own for the product keeps the two apart.
- **A loop with a single pass over the inputs can give back zeros** on an M3 Ultra: 10 of 150 such kernels did, all with 64 sums a thread, none of 2,134 with a second pass. The same text is right on a processor.
- **Memory nobody wrote reads as zeros there,** so a kernel that adds it by mistake looks right.
- **Two chats at the same position:** the batch cache of the model code packs such rows into one. A check must not.
- **`mx.array(x)` copies** in newer MLX (21 ms a GB), where our older build gives another handle: 90 ms before the first word at 300,000 tokens. Slices share the memory.
- **A kernel that does not build raises in the middle of a graph, and later the process ends** ("Invalid Resource"): MLX lets go of buffers that are already in a command buffer.

## What did not work, or brought little

- **A 4-bit output matrix for the drafter:** 4.7 ms a pass instead of 4.35 (M3 Ultra). Half the bytes, but unpacking them for five rows takes longer.
- **Chats in turns,** a round for one, then one for the other: 29 to 35 % for code, nothing for the rest (reckoned).
- **Long chats draft worse:** 2.4 to 2.8 tokens a round instead of 3.0.

## Limits

- The 8.6 GB are the drafter (7.9) and an FP8 copy of the output matrix (0.7). In long chats MLX's pool of freed buffers grows as well, by about 3 GB at 300,000 tokens (seen with the first version); we give it back every 512 tokens.
- No log-probabilities is our choice for now: a round has the exact ones of every token.
- Two Macs: if one stands still for more than 8 to 10 s in the middle of an answer, drafting ends on both until the next load.
- The constants of the chance come from temperature 1 with min-p 0.01; elsewhere they may judge worse.
- Two chats at once were measured live up to 150,000 tokens each, beyond that only on a bench.
- Tried with this one model on these machines, with made-up questions. Long agent sessions were not measured.

## How the bits were compared

0 values differ in all of this: the several-row step on all 40 released layers (281 billion values on the M5 Ultra, 21.9 billion on an M3 Ultra) and with made-up weights up to 1,048,570 tokens (315 billion, M3 Ultra); the check of one conversation at every length from 2 to 530 tokens and up to 1,048,573; checks of two and three chats, 2 to 1,048,550 tokens (95 billion on the M5 Ultra, 73 billion on an M3 Ultra); 12,165 whole rounds of several chats; 75 billion scores of the search; about 500 rounds on the two real Macs with random pauses and planted faults. A conversation read and continued to 500,000 tokens leaves the same files, byte for byte. Every part was built by one Claude agent and taken apart by another with inputs of its own.

The speed tables are older than the last two repairs for several chats (what the load compares, and the rest by the product). Behind them both machines ran again, and every answer was plain writing's. The pair was 1 to 3 % slower, in plain writing 1 to 2. The M5 Ultra ran the DERISKED build: two that think 50 and 65 tok/s, two that write code 69 and 69 (106 answers, about 700 rounds written twice).

The M5 Ultra ran MLX 0.32.5-dev, the pair a 0.32.0-dev build with patches of ours. The weights are the release's own FP4 and FP8 values; the M5 Ultra holds the big lookup tables (Engram) in 6 bits.

Thanks to DeepSeek for the release and its drafter, to [oMLX](https://github.com/jundot/omlx), from whose port our fused decode step and our drafter layers are adapted, to TensorFold for showing how fast exact drafting can be, to [mlx-vlm](https://github.com/Neywa-Labs/mlx-vlm) for the model code, to MLX, and to LazyLocalLLM for tests that anybody can repeat.

Done by the author together with Claude (Anthropic's model).
