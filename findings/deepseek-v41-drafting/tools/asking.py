"""What the two measuring scripts share: the options, asking a server, comparing two answers, made-up long texts.

Standard library only, Python 3.9 or newer. No question and no answer is written to a file or to the screen, only hashes, counts
and times: the texts stay in memory. (If a server refuses a request, the beginning of its reason is kept.)
"""

import argparse
import hashlib
import json
import os
import random
import threading
import time
import urllib.error
import urllib.request


def options(text):
    """The options that both scripts know."""
    parser = argparse.ArgumentParser(description=text, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("url", help="the server, for example http://localhost:8080/v1")
    parser.add_argument("--model", required=True, help="the model's name there")
    parser.add_argument("--out", required=True, help="a file for the results, one JSON line an answer (is added to)")
    parser.add_argument("--plain", metavar="JSON", help='what a request needs to be answered WITHOUT drafts (default: {"logprobs": true}, our server never drafts those)')
    parser.add_argument("--plain-url", metavar="URL", help="or: the same model at another address that never drafts")
    parser.add_argument("--think", metavar="JSON", default='{"enable_thinking": true}', help="what switches thinking on (default: %(default)s)")
    parser.add_argument("--no-think", metavar="JSON", default='{"enable_thinking": false}', help='and off (default: %(default)s; some servers want {"chat_template_kwargs": {"enable_thinking": false}})')
    parser.add_argument("--key-from", metavar="NAME", default="", help="the environment variable that holds the server's key, if it wants one")
    return parser


class Server:
    """An OpenAI-compatible server, asked with a stream."""

    second = 1.0  # how long a second between two chats lasts (the tests shorten it)

    def __init__(self, args):
        self.url, self.model = args.url.rstrip("/"), args.model
        self.plain_url = (args.plain_url or args.url).rstrip("/")
        # at an address of its own a plain request is the very same request
        self.plain = json.loads(args.plain) if args.plain else {} if args.plain_url else {"logprobs": True}
        self.think, self.no_think = json.loads(args.think), json.loads(args.no_think)
        self.headers = {"Content-Type": "application/json"}
        if args.key_from:
            self.headers["Authorization"] = "Bearer " + os.environ[args.key_from]

    def ask(self, body, plain=False, hang_up_after=0):
        """One answer: its parts (thinking, words, tool calls), and what may be written down about it.
        ``plain``: without drafts. ``hang_up_after``: so many pieces."""
        body = dict(body)
        body.update(self.think if body.pop("thinking") else self.no_think)
        body.update(self.plain if plain else {})
        body.update({"model": self.model, "stream": True, "stream_options": {"include_usage": True}})
        request = urllib.request.Request((self.plain_url if plain else self.url) + "/chat/completions", json.dumps(body).encode(), self.headers)
        thinking, words, calls, times, usage, ended, error = [], [], {}, [], {}, "", ""
        sent = time.time()
        try:
            with urllib.request.urlopen(request, timeout=1800) as response:
                for raw in response:
                    line = raw.decode("utf-8", "replace").strip()
                    if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                        continue
                    event = json.loads(line[5:])
                    error = str(event.get("error") or "")[:160] or error
                    usage = event.get("usage") or usage
                    for choice in event.get("choices") or []:
                        ended = choice.get("finish_reason") or ended
                        delta = choice.get("delta") or {}
                        thought, said = delta.get("reasoning_content") or delta.get("reasoning") or "", delta.get("content") or ""
                        thinking.append(thought)
                        words.append(said)
                        for call in delta.get("tool_calls") or []:
                            held, function = calls.setdefault(call.get("index", 0), ["", ""]), call.get("function") or {}
                            held[0] += function.get("name") or ""
                            held[1] += function.get("arguments") or ""
                        if thought or said or delta.get("tool_calls"):
                            times.append(time.time())
                    if hang_up_after and len(times) >= hang_up_after:
                        ended = "hung up"
                        break
        except urllib.error.HTTPError as refusal:  # the server is there and says why
            with refusal:
                reason = " ".join(refusal.read(4000).decode("utf-8", "replace").split())[:160]
            error = "the server refuses the request (HTTP {}): {}".format(refusal.code, reason)
        except Exception as failure:  # told, never hidden
            error = "{}: {}".format(type(failure).__name__, str(failure)[:160])
        text = ("".join(thinking), "".join(words), json.dumps([calls[at] for at in sorted(calls)]))
        tokens, seconds = usage.get("completion_tokens"), times[-1] - times[0] if times else 0.0
        return text, times, {
            "prompt_tokens": usage.get("prompt_tokens"),
            "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
            "tokens": tokens,
            "ended": ended,
            "first_word_s": round(times[0] - sent, 3) if times else None,
            "write_s": round(seconds, 3),
            # from the first piece to the last. (Without a count from the server there is no speed: a piece can be several tokens.)
            "tok_s": round((tokens - 1) / seconds, 2) if tokens and tokens > 1 and seconds else None,
            "longest_wait_s": round(max((b - a for a, b in zip(times, times[1:])), default=0.0), 3),
            "hash": hashlib.sha256("\x00".join(text).encode()).hexdigest()[:20],
            "error": error,
        }

    def ask_at_once(self, bodies, gaps=None, plain=False, hang_ups=None):
        """The answers to all of them, each asked for so many seconds after the first."""
        found, gaps, hang_ups = [None] * len(bodies), gaps or [0] * len(bodies), hang_ups or [0] * len(bodies)

        def one(at):
            time.sleep(gaps[at] * self.second)
            found[at] = self.ask(bodies[at], plain, hang_ups[at])

        workers = [threading.Thread(target=one, args=(at,)) for at in range(len(bodies))]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join()
        return found

    def trouble(self):
        """Is anybody there, and does the server take both kinds of request? An empty text, or what is wrong."""
        for plain in (False, True):
            error = self.ask({"messages": user("Say ok."), "max_tokens": 4, "temperature": 0, "thinking": False}, plain)[2]["error"]
            if error:
                return error if error.startswith("the server refuses") else "the server does not answer: " + error
        return ""


def user(text):
    return [{"role": "user", "content": text}]


def differ(one, other):
    """Where the second answer is not the first one, in words that give nothing of them away. Empty if they are the same."""
    (text, _, facts), (text_2, _, facts_2) = one, other
    if facts["error"] or facts_2["error"]:
        return "NO ANSWER, " + (facts["error"] or facts_2["error"])
    cut = "hung up" in (facts["ended"], facts_2["ended"])
    for part, a, b in zip(("the thinking", "the answer", "the tool calls"), text, text_2):
        if cut:  # an answer that was left early has to be the beginning of the other
            a, b = a[: min(len(a), len(b))], b[: min(len(a), len(b))]
        if a != b:
            place = next((at for at, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            return "DIFFERENT, {} differs at character {} of {} / {}".format(part, place, len(a), len(b))
    for what in () if cut else ("ended", "tokens", "prompt_tokens"):
        if facts[what] != facts_2[what]:
            return "DIFFERENT, {}: {} / {}".format(what, facts[what], facts_2[what])
    return ""


PLACES = ("Aldermoor", "Brightwater", "Caldwell", "Dunmere", "Eastvale", "Fernhill", "Glenrock", "Harrowgate",
          "Ironbridge", "Juniper Bay", "Kestrel Point", "Larkspur", "Merrowdown", "Northcombe", "Oakhurst", "Pinecrest")


def weather_log(first, stop, seed):
    """Lines of a made-up weather log, about 30 tokens each, all different, the same for the same seed."""
    dice, lines = random.Random(seed), []
    for at in range(stop):
        line = "Entry {:06d}: station {} logged {:.1f} C, {} hPa, wind {} km/h from bearing {}.".format(
            at, dice.choice(PLACES), dice.uniform(-20, 40), dice.randint(960, 1040), dice.randint(0, 90), dice.randint(0, 359))
        if at >= first:
            lines.append(line)
    return "\n".join(lines)


def say(*text):
    print(time.strftime("%H:%M:%S"), *text, flush=True)


class Results:
    """The file of the results, and what went wrong so far."""

    def __init__(self, path):
        self.file, self.lines, self.wrong = open(path, "a"), [], []

    def keep(self, **line):
        self.lines.append(line)
        self.file.write(json.dumps(line) + "\n")
        self.file.flush()

    def end(self):
        self.file.close()
        say("{} answers, {} not the same as plain writing{}".format(len(self.lines), len(self.wrong), ": " + ", ".join(self.wrong) if self.wrong else ""))
        return 1 if self.wrong else 0
