# The tools

They need Python 3.9 or newer and nothing else.

**[one_chat.py](one_chat.py)** and **[several_chats.py](several_chats.py)** are the two scripts we measured with, cleaned up for other servers. They ask made-up questions twice with the same seed, once with drafts and once without, compare the two answers and take the times. They write down hashes, counts and times, never a text. This cleaned-up version has been tried on a pretend server and on mlx-lm's own server with a toy model, not yet with a big one.

```
python3 one_chat.py http://localhost:8080/v1 --model NAME --out answers.jsonl
python3 several_chats.py speed http://localhost:8080/v1 --model NAME --out together.jsonl
```

**What your server needs:** the OpenAI chat interface with a stream, a `seed` that it keeps to, a count of the tokens at the end of the stream, and a way to write without drafts. With our server that is a request for log-probabilities, so this is the default. With yours it may be a field in the request (`--plain '{"some_switch": false}'`) or a second start of the server (`--plain-url`).

**If your server refuses a request,** the script tells you its reason. Often it is a field that it does not know, `enable_thinking`. `--think '{}' --no-think '{}'` leaves it out. Some servers want `{"chat_template_kwargs": {"enable_thinking": false}}` instead.

**Before you trust what they say:**

- See first whether your server repeats itself at all. Start it without drafts and run the script with `--plain '{}'`, which asks the very same thing twice. If that already gives other words, the drafts are not to blame.
- If both ways are equally fast, drafts were on in both or off in both.
- Let the Mac cool down. `notifyutil -g com.apple.system.thermalpressurelevel` should say 0. An hour of hard work costs our M5 Ultra about 5 %, enough to hide a gain.

The questions, limits and seeds are the ones behind [../data](../data). Only the long logs are not quite the same: ours had a few more lines in them that another test needed.

**[make_tables.py](make_tables.py)** makes the write-up's speed tables from `../data`, and with `--check` holds every line against the write-up. **[make_charts.py](make_charts.py)** draws the two charts in [../img](../img). **[test_tools.py](test_tools.py)** tries the two scripts on a pretend server: some seconds, no model. [asking.py](asking.py) is what the scripts share.
