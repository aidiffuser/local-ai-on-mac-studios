#!/usr/bin/env python3
"""Two and three chats at once: do they get the words they would get alone, and how fast is each of them?

    python3 several_chats.py speed http://localhost:8080/v1 --model NAME --out together.jsonl
    python3 several_chats.py speed http://localhost:8080/v1 --model NAME --out together.jsonl --groups 0,2 --front 150000
    python3 several_chats.py come-and-go http://localhost:8080/v1 --model NAME --out come-and-go.jsonl

speed        groups of chats, asked at the same moment. Every group is written twice with the same seeds, plainly and as the server
             does it by itself. A chat's speed counts while ALL of the group write: what the last one writes alone does not count.
             The two ways take turns, for a Mac that has worked for an hour is a little slower than a cool one.
come-and-go  chats that come at random moments and end by a limit, a stop string or a hang-up, each against the same question
             alone and plain. The random moments are the same in every run.

How to turn drafts off for the plain way: see one_chat.py.
"""

import hashlib
import random
import sys

from asking import Results, Server, differ, options, say, user, weather_log

# name: (the question, thinking)
QUESTIONS = {
    "code a": ("Write a Python class for a queue on disk that survives a crash, with type hints and tests.", False),
    "code b": ("Write a TypeScript module that reads a CSV file with quoted fields, with types and examples.", False),
    "code c": ("Write a C program that prints the ten longest lines of a file, and explain the memory it uses.", False),
    "thinking a": ("Nine coins look alike, one is lighter. Two weighings are allowed. Show that they are enough, and that one is not.", True),
    "thinking b": ("A train leaves every 25 minutes from 5:40. I need 38 minutes to the station and 7 for coffee. When must I leave to be in time for the train after 9:00?", True),
    "thinking c": ("Should a village keep its small school open? Weigh costs, distance, trust and numbers, then decide.", True),
    "text a": ("Describe an evening in a harbour town in about 500 words, in the past tense.", False),
    "text b": ("Explain to a neighbour why bread rises, in about 500 words, without formulas.", False),
    "text c": ("Write a friendly letter of about 400 words that asks a town to repair a footbridge.", False),
}
GROUPS = (
    ("thinking a", "thinking b"),
    ("text a", "text b"),
    ("code a", "code b"),
    ("code a", "thinking c"),
    ("thinking a", "thinking b", "thinking c"),
    ("code a", "text a", "thinking a"),
    ("code a", "code b", "code c"),
)


def body_of(name, seed, most, front=""):
    question, thinks = QUESTIONS[name]
    text = "Below is a long weather log.\n\n%s\n\nLeave it at that. %s" % (front, question) if front else question
    return {"messages": user(text), "max_tokens": most, "temperature": 1.0, "seed": seed, "thinking": thinks}


def facts_of(found):
    """What may be written down. (The hash is over thinking and answer, without the tool calls: as in data/several_chats.csv.)"""
    text, _, facts = found
    kept = {what: facts[what] for what in ("prompt_tokens", "cached_tokens", "tokens", "ended", "error")}
    return {**kept, "hash": hashlib.sha256("\0".join(text[:2]).encode()).hexdigest()[:20]}


def speeds(found):
    """Tokens a second of each while all of them write, and for how many seconds they all did."""
    if any(len(times) < 3 or not facts["tokens"] for _, times, facts in found):
        return [None] * len(found), 0.0
    first, last = max(times[0] for _, times, _ in found), min(times[-1] for _, times, _ in found)
    if last <= first:
        return [None] * len(found), 0.0
    made = []
    for _, times, facts in found:
        pieces = sum(first < moment <= last for moment in times)
        made.append(pieces * facts["tokens"] / len(times) / (last - first))
    return made, last - first


def speed(server, args, results):
    wanted = [int(each) for each in args.groups.split(",") if each]
    fronts = [weather_log(0, args.front // 30, 1000 + at) for at in range(3)] if args.front else [""] * 3
    for number, names in enumerate(GROUPS):
        if wanted and number not in wanted:
            continue
        ways = {"plain": [], "together": []}
        for turn in range(args.turns):
            bodies = [body_of(name, 100 * number + 10 * turn + at, args.tokens, front) for at, (name, front) in enumerate(zip(names, fronts))]
            if args.front:  # read once, so that both ways find the long part
                for body in bodies:
                    server.ask({**body, "max_tokens": 1})
            made = {}
            for way in ("plain", "together") if turn % 2 == 0 else ("together", "plain"):
                made[way] = server.ask_at_once(bodies, plain=way == "plain")
                each, seconds = speeds(made[way])
                ways[way].append(each)
                for name, found, one in zip(names, made[way], each):
                    results.keep(chats=" + ".join(names), turn=turn + 1, arm=way, chat=name, chats_at_once=len(names), text_in_front=args.front,
                                 tok_s=round(one, 2) if one else None, all_write_s=round(seconds, 2), **facts_of(found))
            for name, plain, together in zip(names, made["plain"], made["together"]):
                problem = differ(plain, together)
                if problem:
                    results.wrong.append("%s in %s" % (name, " + ".join(names)))
                    say("   {}, turn {}: {}".format(name, turn + 1, problem))
        if all(one for way in ways.values() for each in way for one in each):
            mean = {way: [sum(column) / len(column) for column in zip(*each)] for way, each in ways.items()}
            say("{}: {} -> {} tok/s".format(" + ".join(names), *(" / ".join("%.1f" % one for one in mean[way]) for way in ("plain", "together"))))
        else:
            say("{}: no speeds, for they never wrote at the same time, were too short, or the server told no count".format(" + ".join(names)))


def come_and_go(server, args, results):
    for day in range(args.days):
        dice = random.Random(900 + day)
        names = dice.sample(list(QUESTIONS), dice.choice((2, 3, 3, 4)))
        bodies, gaps, hang_ups, at = [], [], [], 0.0
        for place, name in enumerate(names):
            body = body_of(name, 7000 + 10 * day + place, dice.randrange(20, 700))
            if dice.random() < 0.3:
                body["stop"] = [dice.choice(("\n\n", ". ", "```"))]
            if dice.random() < 0.3:
                body["temperature"] = 0
            bodies.append(body)
            gaps.append(at)
            hang_ups.append(dice.randrange(5, 200) if dice.random() < 0.25 else 0)
            at += dice.choice((0.0, 0.5, 2.0, 5.0))
        alone = [server.ask(body, plain=True) for body in bodies]
        found = server.ask_at_once(bodies, gaps, hang_ups=hang_ups)
        for name, plain, other in zip(names, alone, found):
            problem = differ(plain, other)
            results.keep(group=day + 1, chat=name, chats_at_once=len(names), same_words_as_alone=not problem, **facts_of(other))
            if problem:
                results.wrong.append("%s in group %d" % (name, day + 1))
                say("   {}, group {}: {}".format(name, day + 1, problem))
        say("group {}: {} chats, ended by {}".format(day + 1, len(names), ", ".join(facts["ended"] or "?" for _, _, facts in found)))


def main(arguments=None):
    arguments = list(sys.argv[1:] if arguments is None else arguments)
    what = arguments.pop(0) if arguments and arguments[0] in ("speed", "come-and-go") else ""
    parser = options(__doc__)
    parser.add_argument("--groups", default="", help="speed: only these groups, by number from 0 (default: all seven)")
    parser.add_argument("--turns", type=int, default=2, help="speed: how often every group is asked (default: %(default)s)")
    parser.add_argument("--tokens", type=int, default=900, help="speed: max_tokens of every answer (default: %(default)s)")
    parser.add_argument("--front", type=int, default=0, metavar="TOKENS", help="speed: every chat has a made-up text of so many tokens of its own in front")
    parser.add_argument("--days", type=int, default=6, metavar="N", help="come-and-go: how many groups (default: %(default)s)")
    args = parser.parse_args(arguments)
    if not what:
        parser.error("say first what to do: speed or come-and-go")
    server = Server(args)
    trouble = server.trouble()
    if trouble:
        say(trouble)
        return 2
    results = Results(args.out)
    (speed if what == "speed" else come_and_go)(server, args, results)
    return results.end()


if __name__ == "__main__":
    sys.exit(main())
