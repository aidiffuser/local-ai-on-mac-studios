"""Writing with drafts against plain writing, with the toy model: the words, the random keys, the caches, the drafter's memory. Then
the same with mistakes planted on purpose, which this comparison has to find. A test that cannot fail proves nothing.

    python3 test_same_words.py
"""

import collections
import os
import re
import unittest

import mlx.core as mx

import dice
import one_round
import share
from how_many import Rest, how_many
from toy_model import Drafter, Model, Writer, made_up_prompt, same, write_plainly

HERE = os.path.dirname(os.path.abspath(__file__))
# ms of a round with so many rows: one chat, two chats, three chats (M5 Ultra). They decide how many drafts are checked, never a word
ONE = {1: 20.6, 2: 31.7, 3: 36.4, 4: 40.8, 5: 46.2, 6: 51.8}
TWO = {2: 32.6, 3: 32.6, 4: 35.9, 5: 39.2, 6: 42.5, 7: 46.4, 8: 50.7}
THREE = {3: 39.4, 4: 39.4, 5: 43.2, 6: 47.4, 7: 51.1, 8: 56.5}


def say(line):
    print("\n  " + line, end=" ", flush=True)


def text_of(*path):
    with open(os.path.join(HERE, *path)) as file:
        return file.read()


def with_a_mistake(file, right, wrong):
    """Everything in one of the files here, after one piece of its text was replaced."""
    text = text_of(file)
    assert text.count(right) == 1, right
    found = {"__name__": "with_a_mistake"}
    exec(compile(text.replace(right, wrong), file, "exec"), found)
    return found


class Comparison:
    """Counts what differs from plain writing, behind every round."""

    def __init__(self):
        self.rounds = self.tokens = 0
        self.differ = collections.Counter()

    def hold(self, writer, stands):
        """``stands``: plain writing's state behind the same number of words."""
        caches, token, key, memory = stands[len(writer.out)]
        self.differ["caches"] += not all(map(same, writer.chat.kept, caches))
        self.differ["next word"] += writer.decided.item() != token
        self.differ["random key"] += not same(writer.key, key)
        self.differ["drafter's memory"] += not same(writer.chat.memory, memory)

    def found(self):
        return {what: times for what, times in self.differ.items() if times}


def one_chat(seeds, write_round=one_round.write_round, words=36, rubbish=False):
    """Answers of one chat at a time: models that are sure and unsure of their words, drafters that are good and poor.
    ``rubbish``: a drafter that knows nothing of the model."""
    held = Comparison()
    for seed in seeds:
        model = Model(seed=1 + seed % 5, certain=(1.5, 3.0, 4.5, 6.0, 9.0)[seed // 5 % 5])
        prompt, key = made_up_prompt(seed, 130 + seed % 9), mx.random.key(1000 + seed)
        plain, stands = write_plainly(model, prompt, key, words + 6)
        writer = Writer(model, Drafter(model, seed=100 + seed % 7, wrong=100 if rubbish else (0.2, 0.6, 2.0)[seed % 3]), prompt, key)
        while len(writer.out) < words:
            tokens, writer.decided, writer.key, writer.ahead = write_round(
                model, writer.chat, writer.decided, writer.key, writer.ahead, writer.run, lambda chances: how_many(chances, ONE))
            writer.out += tokens
            held.rounds, held.tokens = held.rounds + 1, held.tokens + len(tokens)
            held.hold(writer, stands)
            # the pass that was queued before anybody knew how many drafts are right is the one that is made after the count
            again = writer.run(writer.chat.memory, mx.array([writer.decided.item()]), mx.array(writer.key), writer.chat.length)
            held.differ["queued pass"] += not (same(again.tokens, writer.ahead.tokens) and same(again.chances, writer.ahead.chances))
        held.differ["words"] += writer.out != plain[: len(writer.out)]
    return held


def several_chats(seeds, chats, round_together=share.round_together, words=24):
    """Chats of other lengths, keys and drafters in common checks, each held against itself alone and plain."""
    held, ways = Comparison(), set()
    for seed in seeds:
        model, writers, alone = Model(seed=1 + seed % 5, certain=(3.0, 5.0, 8.0)[seed % 3]), [], []
        for chat in range(chats):
            prompt, key = made_up_prompt(100 * seed + chat, 129 + 5 * chat + seed % 3), mx.random.key(5000 + 10 * seed + chat)
            writers.append(Writer(model, Drafter(model, seed=100 + 7 * seed + chat, wrong=(0.2, 0.6, 2.0)[chat]), prompt, key))
            alone.append(write_plainly(model, prompt, key, words + 40))
        price = TWO if chats == 2 else THREE
        rule, rest = share.Share(chats, price, 24.8 if chats == 2 else 29.9), Rest()
        while min(len(writer.out) for writer in writers) < words and max(len(writer.out) for writer in writers) < words + 30:
            counts, right = round_together(model, writers, rule)
            rest.after_round(rule.won(counts, right))
            ways.add(tuple(counts))
            held.rounds, held.tokens = held.rounds + 1, held.tokens + sum(right) + chats
            for writer, (_, stands) in zip(writers, alone):
                held.hold(writer, stands)
        held.differ["words"] += sum(writer.out != plain[: len(writer.out)] for writer, (plain, _) in zip(writers, alone))
    return held, ways


class TheSameWords(unittest.TestCase):
    def test_one_chat(self):
        held = one_chat(range(30))
        say(f"one chat: 30 answers, {held.rounds} rounds, {held.tokens / held.rounds:.1f} words a round, different: {held.found() or 'nothing'}")
        self.assertEqual(held.found(), {})

    def test_a_drafter_that_proposes_rubbish_costs_time_and_not_a_word(self):
        held = one_chat(range(10), rubbish=True)
        say(f"a drafter that proposes rubbish: 10 answers, {held.tokens / held.rounds:.2f} words a round, different: {held.found() or 'nothing'}")
        self.assertEqual(held.found(), {})

    def test_two_and_three_chats(self):
        for chats in (2, 3):
            held, ways = several_chats(range(6), chats)
            say(f"{chats} chats: 6 groups, {held.rounds} rounds, {held.tokens / held.rounds:.1f} words a round, rows shared in {len(ways)} ways,"
                  f" different: {held.found() or 'nothing'}")
            self.assertEqual(held.found(), {})

    def test_a_drafter_with_the_models_own_scores_is_always_right(self):
        """The test for the keys: with keys one place off no word is wrong, there is only no speed."""
        if not dice.fits_this_mlx():
            self.skipTest("this MLX draws one row with Gumbel noise; draft() is for 0.32.1 or newer")
        for seed in range(200):
            scores, key = (0.5 + seed % 4) * mx.random.normal((1, 200), key=mx.random.key(seed)), mx.random.key(9000 + seed)
            self.assertEqual(dice.draft(scores, key, nudge=False)[0].item(), dice.draw(scores, key)[0].item())


class MistakesOnPurpose(unittest.TestCase):
    def test_in_the_round_of_one_chat(self):
        for name, right, wrong in (
            ("the random key of the row before", "mx.take(keys, right, axis=0)", "mx.take(keys, mx.maximum(right - 1, 0), axis=0)"),
            ("one draw for all rows", "drawn, keys = draw_rows(model.head(h), key)",
             "drawn, keys = mx.random.categorical(model.head(h), key=mx.random.split(key)[1]), draw_rows(model.head(h), key)[1]"),
            ("one row too many kept", "rows.keep(kept) ", "rows.keep(min(kept + 1, 1 + k)) "),
            ("a memory one row too early", "mx.arange(WINDOW) + right + 1", "mx.arange(WINDOW) + right"),
            ("a wrong draft kept if it looked likely", "while kept <= k and drawn[kept - 1] == drafts[kept - 1]:", "while kept <= k and chances[kept - 1] > 0.5:"),
        ):
            with self.subTest(name):
                found = one_chat(range(5, 11), with_a_mistake("one_round.py", right, wrong)["write_round"], words=24).found()
                say(f"planted, {name}: {'found' if found else 'NOT FOUND'} {found}")
                self.assertTrue(found)

    def test_in_the_check_of_several_chats(self):
        for name, right, wrong in (
            ("rows that look back in the first chat", "return part.before(n, own, self.split(h)[self.parts.index(part)])",
             "return self.parts[0].before(n, min(own, self.parts[0].count - 1), self.split(h)[0])"),
            ("rows drawn with the first chat's key", "drawn, keys = draw_rows(own, writer.key)", "drawn, keys = draw_rows(own, writers[0].key)"),
            ("every chat keeps one row more", "part.keep(good + 1)", "part.keep(min(good + 2, part.count))"),
        ):
            with self.subTest(name):
                found = several_chats(range(2), 2, with_a_mistake("share.py", right, wrong)["round_together"], words=12)[0].found()
                say(f"planted, {name}: {'found' if found else 'NOT FOUND'} {found}")
                self.assertTrue(found)


class TheText(unittest.TestCase):
    def test_the_blocks_of_the_write_up_are_the_code_in_these_files(self):
        text = text_of("..", "README.md")
        blocks = re.findall(r"```python\n(.*?)```", text, re.S)
        self.assertEqual(len(blocks), 4)
        for file, block in zip(("dice.py", "one_round.py", "how_many.py", "share.py"), blocks):
            self.assertIn(block, text_of(file), file)
        # (the file's first line says whose kernel it is; the write-up says so in its text)
        self.assertEqual(re.findall(r"```metal\n(.*?)```", text, re.S), [text_of("rows.metal").split("\n", 1)[1]])


if __name__ == "__main__":
    unittest.main()
