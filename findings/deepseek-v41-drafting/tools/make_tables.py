#!/usr/bin/env python3
"""The write-up's speed tables, and the figures in its sentences, made again from the files in ../data. Standard library only.

    python3 make_tables.py              prints them
    python3 make_tables.py --check      holds every line against ../README.md and tells what is not there
"""

import argparse
import csv
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MACHINES = ("M5 Ultra", "two M3 Ultra")
# The pair's plain speed without log-probabilities, measured apart. The runs in ../data ask for them, which costs the pair a little.
PAIR_WITHOUT_LOGPROBS = 49.2


def read(name):
    with open(os.path.join(HERE, "..", "data", name), newline="") as file:
        return list(csv.DictReader(file))


def whole(x):
    """To a whole number, a half goes up."""
    return "%d" % math.floor(x + 0.5)


def mean(numbers):
    numbers = list(numbers)
    return sum(numbers) / len(numbers)


ONE, SEVERAL, WORDS, ROUNDS = read("one_chat.csv"), read("several_chats.csv"), read("words_only.csv"), read("rounds.csv")


# ---- one chat


def answers(run, *kinds, without=()):
    """A run's answers to the 24 questions, or to those of some kinds. (Limits, tool calls, long chats and so on are not among them.)"""
    kinds = kinds or ("copy", "code", "lists", "languages", "thinking", "stories")
    return [line for line in ONE if line["run"] == run and line["kind"] in kinds and line["question"] not in without]


def together(lines, arm):
    """The speed of several answers: all their tokens by all their seconds."""
    return sum(int(line["tokens"]) for line in lines) / sum(float(line[arm + "_write_s"]) for line in lines)


def alone(run, question, arm):
    """The speed of one answer, from its first token to its last."""
    line = next(line for line in ONE if line["run"] == run and line["question"] == question)
    return (int(line["tokens"]) - 1) / float(line[arm + "_write_s"])


def table_of_one_chat():
    lines = ["| one chat, tok/s: plain → now | M5 Ultra | two M3 Ultra |", "|---|---|---|"]
    runs = ("m5-third-questions", "pair-third-questions")
    cells = ["%.1f → **%.1f**" % tuple(together(answers(run), arm) for arm in ("plain", "drafted")) for run in runs]
    lines.append("| **all %d questions** | %s | %s |" % (len(answers(runs[0])), *cells))
    for title, kind in (("a file returned with small changes", "copy"), ("new code", "code"), ("lists and tables", "lists"),
                        ("Dutch and Spanish", "languages"), ("thinking", "thinking"), ("stories, letters, explaining", "stories")):
        cells = ["%.1f → %.1f" % tuple(together(answers(run, kind), arm) for arm in ("plain", "drafted")) for run in runs]
        lines.append("| %s (%d) | %s | %s |" % (title, len(answers(runs[0], kind)), *cells))
    for title, length in (("a 300,000-token chat: greedy / temperature 1", 300000), ("a 1,047,700-token chat, the same", 1047300)):
        cells = []
        for run in ("m5-third-long", "pair-third-long"):
            greedy, sampled = "report-%d-g" % length, "report-%d-t" % length
            cells.append("%.1f → %.1f / %.1f" % (mean(alone(run, name, "plain") for name in (greedy, sampled)), alone(run, greedy, "drafted"), alone(run, sampled, "drafted")))
        lines.append("| %s | %s | %s |" % (title, *cells))
    return lines


# ---- several chats


def speeds(run, chats, way):
    """Tokens a second of each chat of a group, the mean of the turns."""
    lines = [line for line in SEVERAL if line["run"] == run and line["chats"] == " + ".join(chats)]
    return [mean(float(line[way + "_tok_s"]) for line in lines if line["chat"] == chat) for chat in chats]


THINK, TELL, CODE, BOTH = ("thinking a", "thinking b"), ("text a", "text b"), ("code a", "code b"), ("code a", "thinking c")


def table_of_two_chats():
    lines = ["| two chats at once, tok/s of each: plain → now | M5 Ultra | two M3 Ultra |", "|---|---|---|"]
    for title, chats, behind in (("both think", THINK, ""), ("both tell or explain", TELL, ""), ("both write code", CODE, ""), ("code beside thinking", BOTH, ""),
                                 ("both think behind 150,000 tokens", THINK, "-long"), ("both write code behind 150,000", CODE, "-long")):
        cells = [" → ".join("/".join(map(whole, speeds(run + behind, chats, way))) for way in ("plain", "together")) for run in ("m5-third-several", "pair-third-several")]
        lines.append("| %s | %s | %s |" % (title, *cells))
    return lines


def three_chats():
    def of(run, chats):
        return "%s each → %s" % (whole(mean(speeds(run, chats, "plain"))), "/".join(map(whole, speeds(run, chats, "together"))))

    run, think = "m5-third-several", THINK + ("thinking c",)
    return [
        "Three at once, M5 Ultra only: %s when all think, %s when all write code, %s for code, a story and thinking." % (of(run, think), of(run, CODE + ("code c",)), of(run, ("code a", "text a", "thinking a"))),
        "live, three that think: %s" % of("pair-third-several", think),
    ]


# ---- rounds


def rounds(runs, chats, questions=None):
    """{rows in the check: ms of a round}, tokens a round, the share of right drafts."""
    lines = [line for line in ROUNDS if line["run"] in runs and int(line["chats_at_once"]) == chats and (questions is None or line["question"] in questions)]
    ms, count, right, drafts = {}, 0, 0.0, 0
    for line in lines:
        rows, times = int(line["rows_in_the_check"]), int(line["rounds"])
        held = ms.setdefault(rows, [0, 0.0])
        held[0], held[1] = held[0] + times, held[1] + times * float(line["ms_a_round"])
        count, right, drafts = count + times, right + times * float(line["right_drafts_a_round"]), drafts + times * (rows - chats)
    return {rows: total / times for rows, (times, total) in sorted(ms.items())}, chats + right / count, right / drafts


def table_of_rounds():
    lines = ["| ms, live, short chats | plain step | round of 2 rows | 3 | 4 | 5 | 6 | 7 | 8 | tokens a round |", "|---|---|---|---|---|---|---|---|---|---|"]
    for title, name in (("M5 Ultra", "m5"), ("pair", "pair")):
        plain = PAIR_WITHOUT_LOGPROBS if name == "pair" else together(answers("m5-third-questions"), "plain")
        ms, tokens, _ = rounds([name + "-third-questions"], 1)
        lines.append("| %s, one chat | %.1f | %s | %.2f |" % (title, 1000 / plain, " | ".join("%.1f" % ms[rows] if rows in ms else "" for rows in range(2, 9)), tokens))
        run = name + "-third-several"
        plain = mean(speed for chats in (THINK, TELL, CODE, BOTH) for speed in speeds(run, chats, "plain"))
        ms, tokens, _ = rounds([run, name + "-third-come-and-go"], 2)  # (the pair's counters of the latter are not in the file)
        lines.append("| %s, two chats | %.1f | %s | %.1f for both |" % (title, 1000 / plain, " | ".join("%.1f" % ms[rows] if rows in ms else "" for rows in range(2, 9)), tokens))
    return [re.sub(r"\|  (?=\|)", "| ", line) for line in lines]


# ---- figures in sentences


def differs(line):
    """Is the answer with drafts another one than the plain one? By what the script said, and by the two hashes where they are noted."""
    return line["same_words"] != "yes" or line.get("plain_hash") != line.get("drafted_hash", line.get("together_hash"))


def sentences():
    first, second, third = ([together(answers("%s-%s-questions" % (name, version)), "drafted") for name in ("m5", "pair")] for version in ("first", "second", "third"))
    pair_plain = together(answers("pair-third-questions"), "plain")
    seven = [line["question"] for line in answers("m5-third-derisked")]
    seven_by = [mean(alone(run, question, "drafted") for question in seven) for run in ("m5-third-derisked", "m5-third-questions")]
    stories = [together(answers(run, "stories", without=("penalty-16",)), "drafted") for run in ("m5-third-questions", "pair-third-questions")]
    repaired = speeds("m5-repaired-several", THINK, "together") + speeds("m5-repaired-several", CODE, "together")
    weak = speeds("pair-repaired-several", THINK, "plain")[0], speeds("pair-repaired-several", THINK, "together")[0]
    mixed = ("code a", "text a", "thinking a")
    story = speeds("m5-third-several", mixed, "plain")[1], speeds("m5-third-several", mixed, "together")[1]
    beside = speeds("pair-third-several", BOTH, "plain")[1], speeds("pair-third-several", BOTH, "together")[1], speeds("pair-third-several", BOTH, "together")[0]
    a_round = [rounds([run], 1, ["report-%d-%s" % (length, how) for how in "gt"])[1] for run in ("m5-third-long", "pair-third-long") for length in (300000, 1047300)]
    compared = {}
    for machine in MACHINES:
        lines = [line for line in ONE + SEVERAL + WORDS if line["machine"] == machine and line["build"] == "release" and line["version"].startswith("third") and line["run"] != "pair-repaired-in-use"]
        compared[machine] = len(lines), sum(map(differs, lines))
    return [
        "Our first version wrote the 24 questions at %.1f and %.1f tok/s, the second at %.1f and %.1f." % (*first, *second),
        "is never drafted (the others: %.1f and %.1f)" % tuple(stories),
        "(%.1f and %.1f tok/s on average over the same %s questions)" % (*seven_by, {7: "seven"}[len(seven)]),
        "Without them it writes 49.2 tok/s, so its gain over all questions is about %.0f %%, not %.0f." % (100 * third[1] / PAIR_WITHOUT_LOGPROBS - 100, 100 * third[1] / pair_plain - 100),
        "%d answers on the M5 Ultra and %d on the pair with their plain twins" % (compared["M5 Ultra"][0], compared["two M3 Ultra"][0]),
        "two to four chats that come, go and hang up. %d differ." % (compared["M5 Ultra"][1] + compared["two M3 Ultra"][1]),
        "two that think %s and %s tok/s, two that write code %s and %s" % tuple(map(whole, repaired)),
        "one of two that think from %.1f to %.1f" % weak,
        "a story beside code and thinking from %.1f to %.1f" % story,
        "thinking beside code fell from %s to %s while the code rose to %s" % tuple(map(whole, beside)),
        "%.1f %% of the drafts were right instead of 70.7" % (100 * rounds(["m5-third-questions"], 1)[2]),
        "%.1f to %.1f tokens a round instead of 3.0" % (min(a_round), max(a_round)),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="hold them against ../README.md")
    args = parser.parse_args()
    parts = (("One chat", table_of_one_chat()), ("Two chats at once", table_of_two_chats()), ("Three chats at once", three_chats()), ("One round", table_of_rounds()), ("Figures in sentences", sentences()))
    if not args.check:
        for title, lines in parts:
            print("%s\n\n%s\n" % (title, "\n".join(lines)))
        return 0
    with open(os.path.join(HERE, "..", "README.md")) as file:
        text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", file.read())  # (links away, their words stay)
    missing = 0
    for title, lines in parts:
        found = [line in text for line in lines]
        print("%s: %d of %d lines stand in the write-up" % (title, sum(found), len(lines)))
        for line, there in zip(lines, found):
            if not there:
                missing += 1
                print("   NOT THERE: " + line)
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
