"""How many drafts to check, and when to rest.

    python3 how_many.py      what the rule decides for some made-up chances
"""

# ---- from here to the next line of dashes: the write-up's block, word for word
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
# ----


if __name__ == "__main__":
    price = {1: 20.6, 2: 31.7, 3: 36.4, 4: 40.8, 5: 46.2, 6: 51.8}  # ms of a round with so many rows (M5 Ultra, 300,000 tokens)
    print("the chances of five drafts        how many are checked")
    for chances in ((0.99, 0.97, 0.96, 0.95, 0.93), (0.9, 0.8, 0.8, 0.7, 0.6), (0.8, 0.5, 0.9, 0.9, 0.9), (0.5, 0.5, 0.5, 0.5, 0.5), (0.1, 0.1, 0.1, 0.1, 0.1)):
        print(f"{'  '.join(f'{chance:.2f}' for chance in chances):<34}{how_many(chances, price)}")
    # the worst text there is: no draft is ever right
    rest, ms, tokens, rounds = Rest(), 0.0, 0, 0
    while tokens < 4000:
        pause = rest.after_round(1 - price[2] / price[1])
        rounds, tokens, ms = rounds + 1, tokens + 1 + pause, ms + price[2] + pause * price[1]
    print(f"\nA text without one right draft, {tokens} tokens at these prices, against plain writing:")
    print(f"  with the rests:    {100 * (ms / tokens / price[1] - 1):4.1f} % more time, {100 * rounds / tokens:.0f} % of the tokens in rounds with a draft")
    print(f"  without any rest:  {100 * (price[2] / price[1] - 1):4.1f} % more time")
