#!/usr/bin/env python3
"""Does a server that drafts write the same words as without drafts, and how much faster is it?

Every question is asked twice with the same seed: once as it is (the server may draft) and once so that it does not. The words, the
end and the count have to be the same; if not, the place where they part is told. Which of the two goes first takes turns.

    python3 one_chat.py http://localhost:8080/v1 --model NAME --out answers.jsonl
    python3 one_chat.py http://localhost:8080/v1 --model NAME --out answers.jsonl --sets limits,stops,tools,pictures,turns,beside,hang-up
    python3 one_chat.py http://localhost:8080/v1 --model NAME --out long.jsonl --sets long --long 41000,300000

Our server never drafts a request that asks for log-probabilities. If yours does, say how else to turn drafts off:
--plain '{"some_switch": false}' for a field in the request, or --plain-url for a second start of the server without drafts.

The sets:  questions  24 made-up questions: code, thinking, stories, lists, a file returned with changes, Dutch and Spanish
           limits     max_tokens of 1 to 9 and 33: an answer may end at any place of a round
           stops      stop strings, each followed by another question
           tools      tool calls          pictures  made-up pictures          turns  two chats of four turns
           beside     two and four chats at once, later ones join while the first writes: each as it was alone
           hang-up    somebody hangs up in the middle; the next answer has to be right all the same
           long       a made-up log of so many tokens in front, then two questions behind it
"""

import base64
import json
import struct
import sys
import zlib

from asking import Results, Server, differ, options, say, user, weather_log

CODE = '''class Shelf:
    def __init__(self, places):
        self.places = places
        self.items = []

    def put(self, item):
        if len(self.items) >= self.places:
            raise ValueError("the shelf is full")
        self.items.append(item)

    def take(self, name):
        for index, item in enumerate(self.items):
            if item["name"] == name:
                return self.items.pop(index)
        raise KeyError(name)

    def weight(self):
        return sum(item["grams"] for item in self.items)

    def report(self):
        lines = []
        for item in sorted(self.items, key=lambda x: x["name"]):
            lines.append(f"{item['name']:<20}{item['grams']:>8} g")
        return "\\n".join(lines)
'''
MEDIAN = '''def median(values):
    values.sort()
    half = len(values) / 2
    if len(values) % 2:
        return values[half]
    return (values[half] + values[half + 1]) / 2
'''
GREEDY = {"temperature": 0}


def dice(seed, **more):
    return {"temperature": 1.0, "seed": seed, **more}


# (kind, name, thinking, max_tokens, how it draws, the question). A name with -g is greedy, a number is the seed
QUESTIONS = (
    ("code", "cache-g", False, 1400, GREEDY, "Write a Python class for a least-recently-used cache with a time limit per entry, type hints and six pytest tests. Code first, then three sentences."),
    ("thinking", "ferry-g", True, 1000, GREEDY, "A ferry leaves every 35 minutes from 6:10. A cyclist needs 47 minutes to the harbour and leaves home at 8:25. How long do they wait, and when should they have left for a wait under 5 minutes? Check your result."),
    ("stories", "lighthouse-g", False, 900, GREEDY, "Write a calm story of about 500 words about a lighthouse keeper who repairs an old radio."),
    ("lists", "table-g", False, 900, GREEDY, "Compare eight kitchen knives in a Markdown table (name, length, steel, use, care), then give five numbered tips for sharpening."),
    ("copy", "rename-g", False, 900, GREEDY, "Here is a class. Return the whole file with `grams` renamed to `weight_grams` everywhere and a docstring for every method, nothing else.\n\n```python\n" + CODE + "```"),
    ("code", "json-g", False, 1000, GREEDY, "Give a JSON document describing a small library: 6 books with title, year, authors, tags and loans (name, from, to). JSON only."),
    ("languages", "dutch-g", False, 800, GREEDY, "Leg in het Nederlands uit hoe een warmtepomp werkt, in ongeveer 350 woorden, voor iemand zonder technische achtergrond."),
    ("thinking", "bug-g", True, 1200, GREEDY, "Find the mistake in this function and explain it step by step:\n\n```python\n" + MEDIAN + "```"),
    ("thinking", "coins-1", True, 1200, dice(1), "In how many ways can 40 cents be paid with coins of 5, 10 and 20 cents? Reason carefully and list them."),
    ("code", "parser-2", False, 1500, dice(2), "Write a small recursive-descent parser in Python for arithmetic with + - * / and brackets, with error messages that name the column, and a few tests."),
    ("stories", "market-3", False, 800, dice(3), "Describe a morning at a fish market in about 400 words, in the present tense."),
    ("thinking", "schedule-4", True, 1500, dice(4), "Four people cross a bridge at night with one torch; they need 1, 2, 7 and 10 minutes, two at most cross together. What is the least total time? Prove that it is the least."),
    ("lists", "packing-5", False, 900, dice(5, top_p=0.95), "Make a packing list for a five-day hike with a tent for two people: groups, items, weight in grams, and the total."),
    ("code", "sql-6", False, 1300, dice(6, min_p=0.05), "Design a SQL schema for a bicycle rental with customers, bicycles, stations and rides, then eight useful queries with one line of explanation each."),
    ("thinking", "essay-7", True, 1500, dice(7), "Should a small town build a tram? Weigh costs, noise, trust and habit, then decide."),
    ("languages", "spanish-8", False, 800, dice(8), "Explica en español, con ejemplos, la diferencia entre 'por' y 'para'."),
    ("code", "typescript-9", False, 1200, dice(9, top_k=40), "Write a TypeScript function that groups log lines by hour and level, with types, and show its use on ten sample lines."),
    ("stories", "letter-10", False, 800, dice(10), "Write a friendly letter to a neighbour about a shared hedge, about 250 words, then a shorter and firmer version."),
    ("thinking", "primes-11", True, 1500, dice(11), "Show that there are infinitely many primes of the form 4k + 3."),
    ("lists", "quiz-12", False, 1000, dice(12, temperature=0.6), "Write a quiz about the planets: 10 questions with four options each, the right answer marked at the end."),
    ("copy", "extend-13", False, 900, dice(13, temperature=0.6), "Return this file with a method `heaviest` added and everything else unchanged:\n\n```python\n" + CODE + "```"),
    ("code", "rust-14", False, 1300, dice(14), "Write a Rust program that counts words in the files given on the command line, in parallel, and prints the 20 most frequent."),
    ("thinking", "weights-15", True, 2000, dice(15), "You have 12 balls, one is heavier or lighter. Find it and say which in three weighings. Give the full plan."),
    ("stories", "penalty-16", False, 500, dice(16, repetition_penalty=1.05), "Explain to a child why the sea is salty, in about 200 words."),
)


def tool(name, text, needs, **fields):
    return {"type": "function", "function": {"name": name, "description": text, "parameters": {"type": "object", "properties": {field: {"type": kind} for field, kind in fields.items()}, "required": needs}}}


TOOLS = [
    tool("read_file", "Read a text file of the project.", ["path"], path="string", first_line="integer", last_line="integer"),
    tool("write_file", "Write a text file of the project, replacing what is there.", ["path", "content"], path="string", content="string"),
    tool("run_command", "Run a shell command in the project folder and return its output.", ["command"], command="string", timeout_seconds="integer"),
]


def called(name, arguments, result, number="1"):
    """A tool call that has already happened, and what came back."""
    call = {"id": "call_" + number, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}
    return [{"role": "assistant", "content": "", "tool_calls": [call]}, {"role": "tool", "tool_call_id": "call_" + number, "content": result}]


def picture(width, height, shapes, ground):
    """A plain ground with rectangles (x, y, width, height, colour) as a PNG in a data address."""
    lines = []
    for y in range(height):
        line = bytearray([0])
        for x in range(width):
            colour = tuple(min(255, c + (x * 24) // width + (y * 16) // height) for c in ground)
            for left, top, wide, high, paint in shapes:
                if left <= x < left + wide and top <= y < top + high:
                    colour = paint
            line += bytes(colour)
        lines.append(bytes(line))

    def part(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    data = b"\x89PNG\r\n\x1a\n" + part(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)) + part(b"IDAT", zlib.compress(b"".join(lines), 6)) + part(b"IEND", b"")
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(data).decode()}}


def requests(sets):
    """(set, kind, name, request) for the sets that need nothing but one request each."""
    found = [("questions", kind, name, {"messages": user(text), "max_tokens": most, "thinking": thinks, **draws}) for kind, name, thinks, most, draws, text in QUESTIONS]
    for limit in (1, 2, 3, 4, 5, 6, 7, 8, 9, 33):
        found.append(("limits", "token limit", "limit-%d" % limit, {"messages": user("Count from one to forty in words, one number a line."), "max_tokens": limit, "thinking": False, **(GREEDY if limit % 2 else dice(100 + limit))}))
    for number, (stop, text) in enumerate((("\n\n", "Write three short paragraphs about bread."), ("```", "Write a Python function that reverses a string, in a code block, then explain it."),
                                           (" seven", "Count from one to twelve in words on one line, separated by commas."), ("}", "Give a small JSON object with name, age and city, then explain it."))):
        found.append(("stops", "stop string", "stop-%d" % number, {"messages": user(text), "stop": [stop], "max_tokens": 400, "thinking": False, **(GREEDY if number % 2 else dice(200 + number))}))
        found.append(("stops", "stop string", "after-stop-%d" % number, {"messages": user("Name %d rivers and one fact about each." % (number + 4)), "max_tokens": 160, "thinking": False, **dice(210 + number)}))
    task = user("The project has a file shelf.py. Read it, add a method that returns the heaviest item, and write it back.")
    has_read = task + called("read_file", {"path": "shelf.py"}, CODE)
    for name, messages, most, thinks, draws in (
        ("tools-read", task, 500, True, dice(301, temperature=0.6)),
        ("tools-write", has_read, 1500, True, dice(302, temperature=0.6)),
        ("tools-command", has_read + called("write_file", {"path": "shelf.py", "content": CODE}, "written", "2") + user("Now run the tests and tell me what you see."), 500, False, GREEDY),
        ("tools-answer", user("Which files are in the project?") + called("run_command", {"command": "ls -la"}, "total 24\nshelf.py\ntest_shelf.py\nREADME.md\nsetup.cfg"), 600, True, dice(304)),
    ):
        found.append(("tools", "tool call", name, {"messages": messages, "tools": TOOLS, "max_tokens": most, "thinking": thinks, **draws}))
    if "pictures" in sets:
        red, blue, green, yellow = (220, 30, 30), (30, 60, 220), (30, 160, 60), (240, 210, 40)
        chart = picture(640, 480, [(60, 300, 80, 140, red), (190, 200, 80, 240, blue), (320, 90, 80, 350, green), (450, 250, 80, 190, yellow)], (235, 235, 235))
        left = picture(512, 384, [(40, 40, 160, 160, blue), (300, 200, 120, 120, red)], (225, 225, 225))
        right = picture(512, 384, [(40, 40, 160, 160, blue), (300, 60, 120, 120, yellow)], (225, 225, 225))

        def shown(*pictures_and_words):
            return [{"role": "user", "content": [{"type": "text", "text": part} if isinstance(part, str) else part for part in pictures_and_words]}]

        first = shown(chart, "Describe this chart, estimate the height of every bar in percent of the picture and give the numbers as a JSON list.")
        later = first + [{"role": "assistant", "content": "The green bar is the tallest, then blue, yellow and red."}] + user("Write Python code with matplotlib that draws such a chart.")
        both = shown(left, right, "What is the same in both pictures and what differs? Answer in a table.")
        for name, messages, most, thinks, draws in (("picture-chart-g", first, 700, False, GREEDY), ("picture-chart-t", first, 900, True, dice(501)), ("picture-two", both, 600, False, dice(502)), ("picture-later", later, 700, False, dice(503, temperature=0.6))):
            found.append(("pictures", "picture", name, {"messages": messages, "max_tokens": most, "thinking": thinks, **draws}))
    return [each for each in found if each[0] in sets]


CHATS_OF_FOUR_TURNS = (
    (601, False, ("Write a Python function that parses a line like 'name=value; other=3' into a dictionary.", "Now let it accept quoted values with semicolons inside.", "Add type hints and eight tests.", "Explain in five sentences how it works.")),
    (602, True, ("Plan a birthday dinner for six people, one of them eats no gluten.", "The oven is broken. Change the plan.", "Write the shopping list with amounts.", "How long does each step take? Give a timetable from 16:00 on.")),
)


def main(arguments=None):
    parser = options(__doc__)
    parser.add_argument("--sets", default="questions", help="which sets, with commas (default: %(default)s)")
    parser.add_argument("--only", default="", help="only the questions with these names, with commas")
    parser.add_argument("--long", default="41000,300000", help="how many tokens stand in front, for the set long (default: %(default)s)")
    args = parser.parse_args(arguments)
    sets, only, server = args.sets.split(","), set(filter(None, args.only.split(","))), Server(args)
    trouble = server.trouble()
    if trouble:
        say(trouble)
        return 2
    results, alone, turn = Results(args.out), {}, [0]
    body_of = {name: {"messages": user(text), "max_tokens": most, "thinking": thinks, **draws} for _, name, thinks, most, draws, text in QUESTIONS}

    def twice(group, kind, name, body):
        """The same request with and without drafts."""
        order, turn[0] = ("drafted", "plain") if turn[0] % 2 == 0 else ("plain", "drafted"), turn[0] + 1
        found = {}
        for arm in order:
            found[arm] = server.ask(body, plain=arm == "plain")
            results.keep(set=group, kind=kind, question=name, arm=arm, chats_at_once=1, **found[arm][2])
        problem, (plain, drafted) = differ(found["plain"], found["drafted"]), (found[arm][2] for arm in ("plain", "drafted"))
        if problem:
            results.wrong.append(name)
        say("{}: {}, {} tokens, {} -> {} tok/s, longest wait {} s".format(name, problem or "the same words", plain["tokens"], plain["tok_s"], drafted["tok_s"], drafted["longest_wait_s"]))
        alone[name] = found["plain"]
        return found["drafted"]

    def once_more(group, name, chats, found):
        """An answer that was written among others, against the same question alone and plain."""
        problem = differ(alone[name], found)
        results.keep(set=group, question=name, arm="drafted", chats_at_once=chats, same_words_as_alone=not problem, **found[2])
        if problem:
            results.wrong.append("%s (%s)" % (name, group))
        say("{} ({}): {}, {} tokens, {} tok/s".format(name, group, problem or "the same words", found[2]["tokens"], found[2]["tok_s"]))

    for group, kind, name, body in requests(sets):
        if not only or name in only:
            twice(group, kind, name, body)

    if "turns" in sets:
        for seed, thinks, questions in CHATS_OF_FOUR_TURNS:
            messages = []
            for at, question in enumerate(questions):
                messages = messages + user(question)
                text, _, _ = twice("turns", "four turns", "turns-%d-%d" % (seed, at + 1), {"messages": messages, "max_tokens": 900, "thinking": thinks, **dice(seed + 10 * at)})
                messages = messages + [{"role": "assistant", "content": text[1]}]

    if "beside" in sets:
        for names, gaps in ((("parser-2", "coins-1"), (0, 0)), (("typescript-9", "market-3"), (0, 4)), (("cache-g", "essay-7", "packing-5", "spanish-8"), (0, 2, 4, 6))):
            for name in names:
                alone[name] = alone.get(name) or server.ask(body_of[name], plain=True)
            for name, found in zip(names, server.ask_at_once([body_of[name] for name in names], gaps)):
                once_more("beside", name, len(names), found)

    if "hang-up" in sets:
        for pieces, name in ((3, "rust-14"), (40, "letter-10"), (41, "coins-1")):
            alone[name] = alone.get(name) or server.ask(body_of[name], plain=True)
            server.ask(body_of["weights-15"], hang_up_after=pieces)
            once_more("hang-up", name, 1, server.ask(body_of[name]))

    if "long" in sets:
        # one conversation that grows: at every length it is read once, then two questions follow it. (Thinking is on everywhere, for
        # a prompt without it begins otherwise with some models, and the long part would be read again.)
        messages, before = [], 0
        for at, length in enumerate(int(each) for each in args.long.split(",")):
            messages = messages + user("Below is a part of a long weather log.\n\n%s\n\nReply with the word Noted." % weather_log(before // 30, length // 30, 12100000))
            before = length
            _, _, facts = server.ask({"messages": messages, "max_tokens": 32, "temperature": 0, "thinking": True})
            say("read {} tokens ({} were there already), first word after {} s {}".format(facts["prompt_tokens"], facts["cached_tokens"], facts["first_word_s"], facts["error"]))
            messages = messages + [{"role": "assistant", "content": "Noted."}]
            task = messages + user("Write a report of about 700 words on what stands out in this log, with a table and a short Python function that would find such things.")
            for draws, name in ((GREEDY, "report-%d-g"), (dice(400 + at), "report-%d-t")):
                twice("long", "long chat", name % length, {"messages": task, "max_tokens": 1000, "thinking": True, **draws})

    kinds = {}
    for line in results.lines:
        if "kind" in line and line["tok_s"] and line["tokens"] >= 100:
            for kind in (line["kind"], "all of them"):
                held = kinds.setdefault(kind, {}).setdefault(line["arm"], [0, 0.0])
                held[0], held[1] = held[0] + line["tokens"], held[1] + line["write_s"]
    for kind, arms in sorted(kinds.items(), key=lambda each: each[0] == "all of them"):
        if len(arms) == 2:
            plain, drafted = (arms[arm][0] / arms[arm][1] for arm in ("plain", "drafted"))
            print("  {:<14}{:6.1f} -> {:6.1f} tok/s ({:+.0f} %)".format(kind, plain, drafted, 100 * drafted / plain - 100))
    return results.end()


if __name__ == "__main__":
    sys.exit(main())
