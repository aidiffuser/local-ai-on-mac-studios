"""Two or three chats in one check: who gets how many of its rows.

    python3 share.py      two toy chats, one easy to guess and one hard, write in common checks (some seconds, on the processor)
"""

import mlx.core as mx

from dice import draw_rows

# ---- from here to the next line of dashes: the write-up's block, word for word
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
# ----


class Stack:
    """The rows of several chats as one stack: every row looks back in its own chat."""

    def __init__(self, parts):
        self.parts, self.count = parts, sum(part.count for part in parts)
        self.owner = [(part, r) for part in parts for r in range(part.count)]
        self.starts = [sum(part.count for part in parts[:at]) for at in range(len(parts))]

    def split(self, h):
        """Each chat's own rows."""
        return [h[start : start + part.count] for part, start in zip(self.parts, self.starts)]

    def before(self, n, r, h):
        part, own = self.owner[r]
        return part.before(n, own, self.split(h)[self.parts.index(part)])

    def wrote(self, n, h):
        for part, own in zip(self.parts, self.split(h)):
            part.wrote(n, own)


def round_together(model, writers, share):
    """One check for several chats: the write-up tells this in words. (Without the early layers and the queued passes.)
    How many rows each chat had, and how many right drafts."""
    counts = share.rows([writer.ahead.chances.tolist() for writer in writers])
    parts = [writer.chat.next_rows(count) for writer, count in zip(writers, counts)]
    stack = Stack(parts)
    fed = [mx.concatenate([writer.decided, writer.ahead.tokens])[:count] for writer, count in zip(writers, counts)]
    h = model.through(0, len(model.layers), model.embed(mx.concatenate(fed)), stack)
    scores, right = model.head(h), []
    for writer, part, own, tokens, seen in zip(writers, parts, stack.split(scores), fed, stack.split(h)):
        # from here on every chat is alone again: its own key, its own count, its own cache
        drawn, keys = draw_rows(own, writer.key)
        told, tokens, good = drawn.tolist(), tokens.tolist(), 0
        while good < part.count - 1 and told[good] == tokens[good + 1]:
            good += 1
        part.keep(good + 1)
        writer.out += tokens[: good + 1]
        writer.chat.memory = mx.concatenate([writer.chat.memory, seen])[good + 1 : good + 1 + 128]
        writer.decided, writer.key = drawn[good : good + 1], keys[good]
        writer.ahead = writer.run(writer.chat.memory, writer.decided, writer.key, writer.chat.length)
        right.append(good)
    return counts, right


if __name__ == "__main__":
    from toy_model import Drafter, Model, Writer, made_up_prompt, write_plainly

    # ms of a round with so many rows in all, and of a plain step of both chats (M5 Ultra, two short chats, live)
    price, plain_step = {3: 32.6, 4: 35.9, 5: 39.2, 6: 42.5, 7: 46.4, 8: 50.7}, 24.8
    price[2] = price[3]  # (never served, one draft is always taken: any number does)
    model = Model(seed=6, certain=8.0)
    chats = [("easy to guess", made_up_prompt(1, 140), mx.random.key(1), 0.1), ("hard to guess", made_up_prompt(2, 133), mx.random.key(2), 2.5)]
    writers = [Writer(model, Drafter(model, seed=77 + at, wrong=wrong), prompt, key) for at, (_, prompt, key, wrong) in enumerate(chats)]
    share, ms, told = Share(2, price, plain_step), 0.0, []
    while min(len(writer.out) for writer in writers) < 40:
        counts, right = round_together(model, writers, share)
        share.won(counts, right)
        ms += price[sum(counts)]
        told.append("+".join(map(str, counts)))
    print("The rows of every check, those of the easy chat first:")
    print(" ", *told)
    for (name, prompt, key, _), writer in zip(chats, writers):
        count = len(writer.out)
        plain = write_plainly(model, prompt, key, count)[0]
        print(f"{name}: {count / len(told):.1f} words a round, {1000 * count / ms:.0f} tok/s at these prices instead of {1000 / plain_step:.0f};"
              f" the same words as alone and plain: {'yes' if writer.out == plain else 'NO'}")
