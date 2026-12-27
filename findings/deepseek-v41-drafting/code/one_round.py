"""One round: the check of some drafts, with the next pass of the drafter already queued behind it.

    python3 one_round.py      a toy model writes the same text plainly and with drafts (some seconds, on the processor)
"""

import mlx.core as mx

from dice import draw_rows

# ---- from here to the next line of dashes: the write-up's block, word for word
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
# ----


if __name__ == "__main__":
    from how_many import how_many as drafts_to_check
    from toy_model import Drafter, Model, Writer, as_text, made_up_prompt, same, write_plainly

    price = {1: 20.6, 2: 31.7, 3: 36.4, 4: 40.8, 5: 46.2, 6: 51.8}  # ms of a round with so many rows (M5 Ultra, 300,000 tokens)
    words, model, prompt, key = 60, Model(seed=6, certain=6.0), made_up_prompt(2, 140), mx.random.key(7)
    plain, stands = write_plainly(model, prompt, key, words + 6)
    writer, rounds = Writer(model, Drafter(model, wrong=0.3), prompt, key), []
    while len(writer.out) < words:
        tokens, writer.decided, writer.key, writer.ahead = write_round(
            model, writer.chat, writer.decided, writer.key, writer.ahead, writer.run, lambda chances: drafts_to_check(chances, price))
        writer.out += tokens
        rounds.append(as_text(tokens))
    count = len(writer.out)
    caches, token, key, memory = stands[count]
    print("The toy model, one word a step:")
    print("  " + as_text(plain[:30]) + " ...")
    print("The same with drafts, | between two rounds:")
    print("  " + " | ".join(rounds[:12]) + " | ...")
    print(f"{count} words in {len(rounds)} rounds, {count / len(rounds):.1f} a round.")
    print("the same words:              ", "yes" if writer.out == plain[:count] else "NO")
    print("the same next word and key:  ", "yes" if writer.decided.item() == token and same(writer.key, key) else "NO")
    print("the same caches:             ", "yes" if all(map(same, writer.chat.kept, caches)) and same(writer.chat.memory, memory) else "NO")
