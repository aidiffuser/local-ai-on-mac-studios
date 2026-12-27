# Local AI on Mac Studios

[Technical writeup and measurements](https://gist.github.com/aidiffuser/67c7658511a6b9d641e374058ab7522f)

Notes on making big LLMs fast on Mac Studios at home: what worked, what did not, how much it brought, and how to build it.

There are six findings so far. The newest is right below, and [the index of all six](#personal-findings-index) is further down.

## Newest: the same words, 1.7 times as fast

DeepSeek-V4.1-Flash-1214, a large open model, wrote about 50 tokens a second on our Macs. Now it writes **89 on one M5 Ultra** and **82 on two M3 Ultra**, and every answer is word for word the one it would have written before.

**How it works.** The model comes with a small helper that guesses the next five tokens: the drafts. The big model checks them all at once and keeps only those it would have written itself. Checking all five takes about as long as writing two, so right guesses win time. A wrong guess costs a little time, never a word.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="findings/deepseek-v41-drafting/img/one_chat_dark.svg">
    <img src="findings/deepseek-v41-drafting/img/one_chat.svg" width="600" alt="Bar chart: tokens a second with drafts, on one M5 Ultra and on two M3 Ultra. All 24 questions: 89 and 82. Small edits to a file: 140 and 127. New code: 116 and 103. Lists and tables: 87 and 78. Dutch and Spanish: 83 and 72. Thinking: 81 and 76. Stories and letters: 67 and 60. Without drafts it is 48 to 51 for all of them.">
  </picture>
</p>

It works for several chats at once too, and in a conversation of a million tokens, the longest this model takes:

| tokens a second, without → with drafts | one M5 Ultra | two M3 Ultra |
|---|---|---|
| one chat, all 24 questions | 51 → **89** | 48 → **82** |
| one chat, a million tokens in | 46 → **69 to 75** | 38 → **54 to 56** |
| two chats at once, both writing code | 40 each → **67 and 72** | 40 each → **53 and 63** |
| two chats at once, both thinking | 40 each → **48 and 64** | 40 each → **42 and 59** |
| three chats at once, all writing code | 33 each → **41, 46 and 45** | 34 each, without drafts |

<sub>Measured on 26 December 2026. On the two M3 Ultra, the way we ask for an answer without drafts costs about one token a second. Fairly counted, they go from 49 to 82. After two later repairs they ran up to 3 % slower than here, with drafts and without.</sub>

**Good to know.**

- **No word may change.** That is what we were strictest about. We wrote 363 answers twice, with drafts and without: on one Mac and on two, half of them beside other chats, most of them with the usual randomness. None differed. ([How we compare](#how-we-measure))
- **You can have drafts today.** [oMLX](https://github.com/jundot/omlx), [TensorFold](https://github.com/ashhart/TensorFold) and [mlx-serve](https://github.com/ddalcu/mlx-serve) draft with this model, for several chats at once too, and did so before us. oMLX and mlx-serve also do it across two Macs. mlx-serve [reports 88 tokens a second](https://github.com/ddalcu/mlx-serve/releases/tag/v26.11.2) on two M3 Ultra, in a test of its own.
- **How fast is ours next to them?** In [LazyLocalLLM's tests](https://github.com/LazyLocalLLM/m5-ultra-512-benchmarks) other engines write mixed text at 60 to 86 tokens a second on one M5 Ultra. We ran their recipe with prompts of our own and the version before this one: 70 to 78. So we are well in the field, not ahead of it.
- **What is hard to guess gains least.** Stories go from 51 to 67. Beside an easy chat, a hard one can even become about a tenth slower.
- **It takes 8.6 GB more memory** in every Mac.
- **The weights are DeepSeek's own,** in 4 and 8 bits, not compressed further. The one exception: the big lookup tables, which the M5 Ultra holds in 6 bits.

**[Read the whole finding](findings/deepseek-v41-drafting)**: plain words first, then all the numbers, the traps, and code you can run.

## Personal Findings Index

Every page starts in plain words and goes deep after that. The older ones also say what has changed since.

- **[Drafts that never change a word](findings/deepseek-v41-drafting)** (December 2026)<br>A small helper guesses the next tokens and the big model checks them: the same answers, sooner. **51 → 89 tokens a second** on one M5 Ultra.
- **[Two Macs, one model: why the GPUs kept waiting](findings/two-mac-decode-anatomy)** (September 2026)<br>The GPUs ran dry while the two Macs handed out work and agreed on what comes next. Two small changes won much of that time back: the second alone made writing **10 to 24 % faster**, on four models.
- **[DeepSeek-V4-Flash: making long texts usable on two Macs](findings/deepseek-v4-flash-campaign)** (August 2026)<br>Reading a long text took 18 minutes, and writing got slower and slower. We found four causes in one day and removed them. A text of 128,000 tokens is read at **510 tokens a second instead of 124**.
- **[GLM-5.2: three gains and six dead ends in one day](findings/glm52-kernel-gains)** (July 2026)<br>Three improvements in the GPU code, all of them now in oMLX, and six ideas that failed, with the reasons. Writing got **6.7 % faster** at 131,000 tokens (3.1 % in the version that oMLX merged).
- **[GLM-5.2: putting the guessing layer back](findings/glm52-mtp)** (July 2026)<br>The versions for Macs had lost the layer that guesses the next token, and we put it back. **46 to 82 % of its guesses** are right, and on our two Macs it still won no time.
- **[GLM-5.2: reading long texts without the giant table](findings/glm52-sparse-prefill)** (July 2026)<br>It reads faster, needs a quarter of the extra memory, and still finds every fact we hid, in texts of up to **539,000 tokens**.

## The Macs

- **One Mac:** a Mac Studio with M5 Ultra and 512 GB of memory.
- **Two Macs that work as one:** two Mac Studios with M3 Ultra and 512 GB each, joined by Thunderbolt 5. Each does half of every step, and they add up the halves over the cable.

Both run our own version of [exo](https://github.com/exo-explore/exo), which uses [MLX](https://github.com/ml-explore/mlx). The five older findings were measured on the two M3 Ultra.

## How we measure

**Speed.** We ask the model through its server, as an app would, and divide the tokens of an answer by the seconds from the first to the last. Before and after run on the same Mac, with the same questions, which we make up ourselves.

**Word for word.** A language model draws every next token with dice, from the few that are likely. With the same question and the same dice it has to write the same text again. So we ask everything twice with the same dice, once plainly and once the fast way, and compare the two texts. "Word for word" means that they are the same to the last character. This holds within one setup: an M5 Ultra and two M3 Ultra may word the same answer differently. The pages of the older findings say how exact those are.

**Numbers.** A number here is measured, or it is called an estimate. What failed is written down as well.

**Check your own.** [The scripts we measured with](findings/deepseek-v41-drafting/tools), cleaned up, should work with other servers too, if they speak the OpenAI interface. They ask every question twice, with drafts and without, and tell you whether a word changed and how much time it saved. So far we have tried this version on a pretend server and on mlx-lm's own server with a toy model.

## What is not here

Our own version of exo is private. The ideas and the main pieces are written out on every page, for the newest finding also as small programs that run. Where a change fits an open project, we offer it there: [four are in oMLX](https://github.com/jundot/omlx/pulls?q=is%3Apr+is%3Amerged+author%3Aaidiffuser) and [one is in mlx-lm](https://github.com/ml-explore/mlx-lm/pull/1454), others are still open.

There are no model weights here either. They come from the people who made them.

## Questions and corrections

Open an [issue](../../issues). Say which Mac and which model, and what you saw. If a number looks wrong to you, we want to know.

## Thanks

This stands on the work of others:

- [exo](https://github.com/exo-explore/exo) lets several Macs run one model.
- [MLX](https://github.com/ml-explore/mlx) and [mlx-lm](https://github.com/ml-explore/mlx-lm) do the maths on Apple silicon.
- [oMLX](https://github.com/jundot/omlx) is where some of our fastest GPU code began, and our drafter too.
- [mlx-vlm](https://github.com/Neywa-Labs/mlx-vlm) is where our model code for DeepSeek-V4.1 comes from.
- [TensorFold](https://github.com/ashhart/TensorFold) had drafts that change no word before we did, oMLX too for answers without randomness, and [mlx-serve](https://github.com/ddalcu/mlx-serve) behind a switch. We learned from reading all three.
- DeepSeek, Z.ai and Xiaomi made the models and gave them away.
- [LazyLocalLLM](https://github.com/LazyLocalLLM/m5-ultra-512-benchmarks) measures engines like these in the open. That repository gave us the idea for this one.

Done by aidiffuser together with Claude (Anthropic).

## Licence

[Apache-2.0](LICENSE), for code and text. What comes from whom is in the [NOTICE](NOTICE).
