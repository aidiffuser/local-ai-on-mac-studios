# The measurements

Counts, times and hashes of answers to made-up questions, from 25 and 26 December 2026. No question and no answer is in these files. The questions stand in [../tools](../tools).

`python3 ../tools/make_tables.py` makes the write-up's speed tables from them. With `--check` it holds every line against the write-up.

| file | what one line is | lines |
|---|---|---|
| [one_chat.csv](one_chat.csv) | a question, answered twice by a chat that writes alone: plainly and with drafts | 228 |
| [several_chats.csv](several_chats.csv) | one chat of a group of two or three that began together. The group wrote twice | 97 |
| [beside_others.csv](beside_others.csv) | an answer written while other chats came and went, or right after somebody had hung up | 27 |
| [words_only.csv](words_only.csv) | an answer that was written only to compare its words | 272 |
| [rounds.csv](rounds.csv) | the rounds of an answer that had so many rows, and how long they took | 561 |

The first four hold 624 comparisons with plain writing. None differs.

## The columns

**In every file**

| column | |
|---|---|
| `run` | one start of the measuring script, see the list below |
| `machine` | `M5 Ultra`: one Mac Studio. `two M3 Ultra`: two of them as a pair |
| `build` | the weights. `release`: DeepSeek-V4.1-Flash-1214. `DERISKED`: Blackfrost's build of it |
| `version` | of our drafting. `third` is the one in the write-up. `third repaired`: after the last two repairs for several chats |

**one_chat.csv**

| column | |
|---|---|
| `kind` | the 24 questions: `code`, `thinking`, `stories` (letters and explaining too), `lists`, `copy` (a file returned with small changes), `languages` (Dutch and Spanish). The others: `long chat` (a report on a made-up log of 300,000 or 1,047,300 tokens), `picture`, `tool call`, `token limit` (an answer may end after 1 to 9 or 33 tokens), `stop string`, `four turns` |
| `question` | its name in [one_chat.py](../tools/one_chat.py). `-g` means greedy. In the 24 questions a number is the seed |
| `drawn` | `greedy` (temperature 0) or `sampled` |
| `chats_at_once` | how many chats wrote: here always 1 |
| `prompt_tokens`, `tokens` | read and written, as the server counts them. Empty for tool calls: there it told none |
| `ended` | `stop`, `length` (it reached its limit of tokens) or `tool call` |
| `plain_tok_s`, `drafted_tok_s` | tokens a second, from the first token to the last |
| `plain_write_s`, `drafted_write_s` | the seconds of that. The write-up divides all tokens of a kind by all their seconds |
| `plain_longest_wait_s`, `drafted_longest_wait_s` | the longest pause between two pieces of the stream |
| `same_words` | `yes`: the words, the count and the end are the same |
| `plain_hash`, `drafted_hash` | the first 20 digits of the SHA-256 of the thinking, the answer and the tool calls |

**several_chats.csv.** What is new here:

| column | |
|---|---|
| `chats_at_once`, `chats` | how many, and who they were. Their questions: [several_chats.py](../tools/several_chats.py) |
| `turn` | a group was asked once or twice, with other seeds each time |
| `chat` | the one that this line is about |
| `text_in_front` | 150000: every chat had a made-up log of so many tokens of its own in front |
| `plain_tok_s`, `together_tok_s` | this chat's tokens a second **while all of them wrote** |
| `plain_all_write_s`, `together_all_write_s` | for how many seconds all of them wrote |
| `plain_hash`, `together_hash` | as above, of the thinking and the answer |

The longest wait was not noted in these runs.

**beside_others.csv.** `how`: `beside others` (two or four chats, the later ones came while the first wrote) or `after a hang-up`. `tok_s` counts the answer's whole time, whoever wrote beside it. `same_words_as_alone`: against the same question, alone and plain, in the same run. `longest_wait_s` and `hash` are those of the answer among the others.

**words_only.csv.** In most of these runs the server wrote every 20th round once more plainly and compared all bits. That takes time, so there are no speeds here. `how` is as above, or `alone`, `asked at once` (a group as in several_chats.csv) or `come and go`: chats that came at random moments and ended by a limit, a stop string or a hang-up. Somebody who has hung up is told no counts.

**rounds.csv** comes from the server's own counters. The M5 Ultra's rounds of two chats are those of `m5-third-several` and `m5-third-come-and-go` together.

| column | |
|---|---|
| `stretch` | a number for an answer, or for a stretch of time in which the same chats wrote together |
| `question` | for one chat only |
| `rows_in_the_check` | decided tokens and drafts together |
| `rounds` | how many of the stretch's rounds had so many rows |
| `right_drafts_a_round`, `ms_a_round` | their means. Tokens a round = chats at once + right drafts |

## The runs

| run | what was asked |
|---|---|
| `m5-first-questions`, `pair-first-questions` | the 24 questions, our first version |
| `m5-second-questions`, `m5-second-long` | the 24 questions and the long chats, second version |
| `pair-second-questions`, `pair-second-long` | the same on the pair, and limits, stop strings, tools, pictures, turns, chats beside others |
| `m5-third-questions`, `m5-third-long`, `m5-third-several` | **the write-up's tables, M5 Ultra** |
| `m5-third-several-long` | two chats behind 150,000 tokens each, with the DERISKED build. Also in the tables |
| `m5-third-derisked` | seven of the questions, pictures and chats beside others, DERISKED |
| `pair-third-questions`, `pair-third-long`, `pair-third-several`, `pair-third-several-long` | **the write-up's tables, the pair** |
| `pair-third-derisked` | as on the M5 Ultra |
| `m5-repaired-several`, `pair-repaired-several`, `pair-repaired-questions` | once more after the last two repairs |
| `pair-repaired-in-use` | four questions once the repaired version was in daily use. Not in the write-up's count |
| `...-words...`, `...-come-and-go` | only the words were compared |

## Good to know

- **The two machines write different answers to the same question,** with and without drafts. They add their sums in another order, so the last bits differ, and now and then another word wins. "The same words" always means the same machine and the same build.
- **The versions write the same answers.** 56 questions were asked in more than one run, by two to four versions of our code. Each has one and the same hash on its machine.
- **One plain answer is far too slow:** `lighthouse-g` in `pair-third-derisked`, 12 tok/s. We do not know why. Perhaps something else kept that Mac busy. It is in no table.
- **After a hang-up** an answer can be slow because the server is still writing for the one who left.
- **The pair drafted three chats at once in `pair-third-several`,** to see what it brings. It did not pay. Since then it drafts two, and three write plainly, as in `pair-repaired-several`.
- **The last 160 tokens** of the answers behind 1,047,300 tokens lie beyond the model's window and are written plainly.
- **Not in here:** the table "What each part brought" comes from benches and replays inside our private fork. The pair's plain speed without log-probabilities (49.2 tok/s) was measured apart. Of the 106 answers of the repaired version on the M5 Ultra, 66 are here. The other 40 are only in a log.
