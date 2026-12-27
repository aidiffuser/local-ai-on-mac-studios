"""A toy model with the parts that the write-up's code needs, on the processor. Nothing here is fast or clever.

Two layers look back on a window of 128 tokens, three keep a store that grows with the conversation, and a small drafter knows
the model roughly. Every row is worked out by itself, so its bits do not hang on its neighbours: that is what the write-up's
several-row kernels have to achieve on a real GPU, and what everything else here takes for granted.
"""

import random

import mlx.core as mx

from dice import draw, draw_drafts

mx.set_default_device(mx.cpu)
WORDS = """a the my one old small red quiet warm slow boat lamp bread river garden window letter bridge morning baker cat radio
    harbour teacup sleeps sings waits floats opens finds paints carries under behind near with and but while because again softly
    twice never today outside home .""".split()
VOCABULARY, CONTEXT, WINDOW, LAYERS, EARLY = len(WORDS), 24, 128, 5, 2
WIDTH = VOCABULARY + CONTEXT  # a row: which token it is (one place is 1), then what the layers found


def made(shape, seed, size=1.0):
    """Made-up weights, the same for the same seed."""
    return size * mx.random.normal(shape, key=mx.random.key(seed))


class Model:
    """``certain``: how strongly it prefers some next tokens to others."""

    def __init__(self, seed=1, certain=3.0):
        self.after = made((VOCABULARY, VOCABULARY), seed, certain)  # what likes to follow which token
        self.mix = [made((WIDTH, CONTEXT), seed + 10 + n, 0.3) for n in range(LAYERS)]
        self.look = [made((WIDTH, CONTEXT), seed + 20 + n, 0.3) for n in range(LAYERS)]
        self.out = made((CONTEXT, VOCABULARY), seed + 30, 0.15)
        self.layers = list(range(LAYERS))

    def embed(self, tokens):
        """[rows] -> [rows, WIDTH]"""
        return mx.concatenate([mx.eye(VOCABULARY)[tokens], mx.zeros((tokens.size, CONTEXT))], axis=1)

    def through(self, first, stop, h, rows):
        """The layers from ``first`` up to ``stop`` for all rows, one row after the other."""
        for n in range(first, stop):
            done = []
            for r in range(rows.count):
                before = rows.before(n, r, h)  # what row r may look back on, its own row last
                found = mx.tanh(h[r : r + 1] @ self.mix[n] + before.mean(axis=0, keepdims=True) @ self.look[n])
                done.append(mx.concatenate([h[r : r + 1, :VOCABULARY], h[r : r + 1, VOCABULARY:] + found], axis=1))
            rows.wrote(n, h)
            h = mx.concatenate(done)
        if stop == LAYERS:
            rows.seen = h
        return h

    def head(self, h):
        """The scores of the next token, a row at a time: [rows, VOCABULARY]"""
        return mx.concatenate([row @ mx.concatenate([self.after, self.out]) for row in mx.split(h, h.shape[0])])


class Chat:
    """One conversation: what every layer keeps of it, and the drafter's memory (what the last 128 tokens were in the model)."""

    def __init__(self):
        self.length = 0
        self.kept = [mx.zeros((0, WIDTH)) for _ in range(LAYERS)]
        self.memory = mx.zeros((0, WIDTH))

    def next_rows(self, count):
        return Rows(self, count)


class Rows:
    """The next ``count`` tokens of a conversation as rows: row r is the conversation r tokens further on."""

    def __init__(self, chat, count):
        self.chat, self.count, self.new, self.seen, self.open = chat, count, {}, None, True

    def before(self, n, r, h):
        held = mx.concatenate([self.chat.kept[n], h[: r + 1]])
        return held[-WINDOW:] if n < EARLY else held

    def wrote(self, n, h):
        self.new[n] = h

    def narrow(self, count):
        """Fewer rows than begun: only as long as no store that grows has entries of them."""
        assert all(n < EARLY for n in self.new)
        self.count, self.new = count, {n: h[:count] for n, h in self.new.items()}

    def keep(self, kept):
        """The first ``kept`` rows count, the others never were."""
        assert self.open and 1 <= kept <= self.count and len(self.new) == LAYERS
        for n, h in self.new.items():
            held = mx.concatenate([self.chat.kept[n], h[:kept]])
            self.chat.kept[n] = held[-WINDOW:] if n < EARLY else held
        self.chat.length += kept
        self.open = False


class Pass:
    """What a pass of the drafter gives: five drafts, and for each the chance that it is right."""

    def __init__(self, tokens, chances):
        self.tokens, self.chances = tokens, chances


class Drafter:
    """Knows what likes to follow which token and the last row of its memory, the rest a little. ``wrong``: how far it is off."""

    def __init__(self, model, seed=77, wrong=0.5):
        self.after = model.after + made(model.after.shape, seed, wrong)
        self.out = model.out

    def run(self, memory, decided, key, position):
        """A pass behind the decided token at ``position``."""
        last = memory[-1:, VOCABULARY:] @ self.out
        mean = memory[:, VOCABULARY:].mean(axis=0, keepdims=True) @ self.out
        where = mx.sin(mx.arange(VOCABULARY) * (mx.array(position) % 7 + 1))[None] * 0.05

        def scores_at(place, before):
            scores = self.after[before] + (0.7 * last + 0.3 * mean) * 0.8**place + where
            sure = mx.softmax(scores, axis=-1).max(axis=-1)
            return scores, mx.log(sure / (1.0001 - sure))  # (a made-up confidence head: how sure the drafter is itself)

        return Pass(*draw_drafts(scores_at, decided, key))


def one_step(model, chat, token, seen):
    """A plain step: one row through all layers. ``seen`` gathers what the drafter's memory is made of."""
    rows = chat.next_rows(1)
    h = model.through(0, len(model.layers), model.embed(mx.array([token])), rows)
    seen.append(rows.seen)
    rows.keep(1)
    return model.head(h)


class Writer:
    """A chat that has read its prompt and writes with drafts: its cache, its decided token, its random key, the next pass."""

    def __init__(self, model, drafter, prompt, key):
        self.chat, self.run, self.out, seen = Chat(), drafter.run, [], []
        for token in prompt:
            scores = one_step(model, self.chat, token, seen)
        self.chat.memory = mx.concatenate(seen[-WINDOW:])
        self.decided, self.key = draw(scores, key)
        self.ahead = self.run(self.chat.memory, self.decided, self.key, self.chat.length)


def write_plainly(model, prompt, key, words):
    """The tokens of plain writing, and how everything stands behind each of them: caches, next token, random key, memory."""
    chat, seen = Chat(), []
    for token in prompt:
        scores = one_step(model, chat, token, seen)
    out, stands = [], {}
    decided, key = draw(scores, key)
    for _ in range(words):
        out.append(decided.item())
        scores = one_step(model, chat, out[-1], seen)
        decided, key = draw(scores, key)
        stands[len(out)] = ([mx.array(a) for a in chat.kept], decided.item(), key, mx.concatenate(seen[-WINDOW:]))
    return out, stands


def as_text(tokens):
    return " ".join(WORDS[token] for token in tokens)


def made_up_prompt(seed, length):
    pick = random.Random(seed)
    return [pick.randrange(VOCABULARY) for _ in range(length)]


def same(a, b):
    """The same shape and the same values."""
    return a.shape == b.shape and bool(mx.array_equal(a, b).item())
