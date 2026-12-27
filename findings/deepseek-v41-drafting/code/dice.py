"""The same dice for the big model and its drafter, and what they say of a draft.

    python3 dice.py      how often a made-up drafter is right, with and without the same dice (some seconds, on the processor)
"""

# ---- from here to the next line of dashes: the write-up's block, word for word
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
# ----


def fits_this_mlx():
    """Does ``draft`` pick what ``draw`` would? With MLX 0.32.1 or newer, yes: it draws one row with one number along the running
    sum. Older ones add Gumbel noise, and then the shared dice of this file help little. No word changes either way."""
    for seed in range(20):
        scores, key = 3 * mx.random.normal((1, 1000), key=mx.random.key(seed)), mx.random.key(100 + seed)
        if draft(scores, key, nudge=False)[0].item() != draw(scores, key)[0].item():
            return False
    return True


if __name__ == "__main__":
    mx.set_default_device(mx.cpu)
    draws, own_dice, same_dice, speaks = 1500, 0, 0, []
    for seed in range(draws):
        a, b, c, d = mx.random.split(mx.random.key(seed), 4)
        big = (1.0 + seed % 4) * mx.random.normal((1, 300), key=a)  # the big model's scores, sometimes sure, sometimes not
        small = big + 0.6 * mx.random.normal((1, 300), key=b)  # the drafter's: nearly those
        token = draw(big, c)[0].item()
        own_dice += draft(small, d, nudge=False)[0].item() == token
        guess, x, _ = draft(small, c, nudge=False)
        same_dice += guess.item() == token
        speaks.append((x.item(), guess.item() == token))
    speaks.sort()
    fifth, right = draws // 5, lambda some: sum(good for _, good in some) / len(some)
    print(f"MLX {mx.__version__}, {draws} draws with made-up scores.")
    print("How often is a draft the token that the big model then draws?")
    print(f"  the drafter has dice of its own:   {own_dice / draws:.2f}")
    print(f"  both have the same dice:           {same_dice / draws:.2f}")
    print("The number is known before the check, so a clear draw can be told from a close one:")
    print(f"  the fifth with the closest draws:  {right(speaks[:fifth]):.2f}")
    print(f"  the fifth with the clearest draws: {right(speaks[-fifth:]):.2f}")
    always = shifted = 0
    for seed in range(300):
        scores, key = 3 * mx.random.normal((1, 300), key=mx.random.key(seed)), mx.random.key(9000 + seed)
        token = draw(scores, key)[0].item()
        always += draft(scores, key, nudge=False)[0].item() == token
        shifted += draft(scores, mx.random.split(key)[0], nudge=False)[0].item() == token
    print("The test for the keys, a drafter with the big model's own scores:")
    print(f"  as written:                        {always / 300:.2f} (it must be 1.00)")
    print(f"  keys one place off:                {shifted / 300:.2f} (no word would show it, only the speed)")
    if not fits_this_mlx():
        print("This MLX draws one row with Gumbel noise. draft() is for MLX 0.32.1 or newer, so here its drafts are seldom right.")
