# The write-up's code, running

A toy model on the processor writes nonsense, once word by word and once with drafts. Both have to be the same. It needs MLX (`pip install mlx`, 0.32.1 or newer) and nothing else.

| command | what it shows |
|---|---|
| `python3 one_round.py` | one chat with drafts, round by round. The words, the random key and the caches are those of plain writing |
| `python3 dice.py` | what it brings if the model and its drafter have the same dice, and what the dice say of a draft |
| `python3 how_many.py` | how many drafts the rule checks, and what a text costs in which no draft is ever right |
| `python3 share.py` | two chats in one check, and who gets how many of its rows |
| `python3 test_same_words.py` | all of it against plain writing, about 10 seconds. A drafter that proposes rubbish may cost time and not a word. Eight mistakes planted on purpose have to be found |
| `python3 rows_metal.py` | the kernel in [rows.metal](rows.metal) against MLX's own product of one row. This one needs a Mac's GPU and numpy |

What `one_round.py` prints:

```text
The toy model, one word a step:
  the softly under with and waits red baker garden again lamp window letter ...
The same with drafts, | between two rounds:
  the softly | under | with and | waits | red baker garden again | lamp | ...
62 words in 23 rounds, 2.7 a round.
the same words:               yes
the same next word and key:   yes
the same caches:              yes
```

- The middle of `dice.py`, `one_round.py`, `how_many.py` and `share.py` is the write-up's block, word for word. [The test](test_same_words.py) holds them against the [README](../README.md). [toy_model.py](toy_model.py) is what they run with.
- **The toy makes one thing easy that is hard on a real GPU:** it works out every row by itself, so a row has the bits of a plain step from the start. That a kernel for several rows can give those bits too is what `rows.metal` is about. It was compared on an M3 Ultra: 0 of 1.5 million results differ. `rows_metal.py` is a shorter form of that comparison, and so far it has only been tried on a stand-in for the GPU.
- `rows.metal` is MLX's own kernel for one row (`fp_qmv_fast`) written out for several, and `draft()` follows the way `mx.random.categorical` draws one row. Whose work that is stands in the [NOTICE](../../../NOTICE).
- With MLX 0.32.0 or older the words are the same as well, but the dice help little, and the test for them is skipped.
