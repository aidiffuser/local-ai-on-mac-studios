#!/usr/bin/env python3
"""The two charts in ../img, drawn from the files in ../data: a light and a dark version of each. Standard library only.

    python3 make_charts.py

Grey is what a chat writes without drafts, colour is what the drafts add. The front page of this repository shows the first chart too.
"""

import os

from make_tables import BOTH, CODE, HERE, TELL, THINK, answers, speeds, together, whole

INK = {
    "": {"page": "#ffffff", "edge": "#d1d9e0", "text": "#1f2328", "quiet": "#59636e", "plain": "#a8b1bb", "one": "#257de0", "two": "#f47230"},
    "_dark": {"page": "#0d1117", "edge": "#3d444d", "text": "#f0f6fc", "quiet": "#9198a1", "plain": "#565f69", "one": "#338ced", "two": "#e76624"},
}
SETUPS = ("one", "two")  # one M5 Ultra, two M3 Ultra: their colours, and the order of the two bars
# Narrow and with large letters: the charts are read on phones too.
WIDTH, MARGIN, BARS_FROM, THICK, STEP = 560, 20, 184, 14, 44
FONT = "system-ui, -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"


def text(x, y, words, ink, size=15, weight=400):
    return '<text x="%.1f" y="%.1f" font-size="%d" font-weight="%d" fill="%s">%s</text>' % (x, y, size, weight, ink, words)


def line(y, ink):
    return '<path d="M%d %.1fH%d" stroke="%s"/>' % (MARGIN, y, WIDTH - MARGIN, ink["edge"])


def key(at, words, ink):
    """What one of the four marks stands for: grey, an empty box, the two colours."""
    x, y = (MARGIN, 280)[at % 2], (88, 113)[at // 2]
    paint = ('fill="%s"' % ink["plain"], 'fill="none" stroke="%s"' % ink["plain"], 'fill="%s"' % ink["one"], 'fill="%s"' % ink["two"])[at]
    return '<rect x="%d" y="%d" width="12" height="12" rx="2" %s/>%s' % (x, y - 11, paint, text(x + 18, y, words, ink["quiet"])) if words else ""


def bar(y, plain, drafts, scale, colour, ink):
    """Grey as far as the chat comes without drafts, a gap of two pixels, what the drafts add, and the number. If the chat became
    slower, the grey ends sooner and an empty box shows what is missing."""
    middle, end = (BARS_FROM + speed * scale for speed in sorted((plain, drafts)))
    paint = 'fill="%s"' % ink[colour] if drafts > plain else 'fill="none" stroke="%s"' % ink["plain"]
    r = max(0.0, min(4.0, end - middle - 1))  # the round end
    return "".join((
        '<rect x="%d" y="%d" width="%.1f" height="%d" fill="%s"/>' % (BARS_FROM, y, middle - BARS_FROM - 1, THICK, ink["plain"]),
        '<path d="M%.1f %dH%.1fa%.1f %.1f 0 0 1 %.1f %.1fv%.1fa%.1f %.1f 0 0 1 -%.1f %.1fH%.1fz" %s/>' % (middle + 1, y, end - r, r, r, r, r, THICK - 2 * r, r, r, r, r, middle + 1, paint),
        text(end + 6, y + THICK - 1.5, whole(drafts), ink["text"]),
    ))


def chart(name, title, told, keys, parts):
    """``keys``: what grey, an empty box and the two colours stand for. ``parts``: (heading, bold, rows), a row: (its name, for each setup:
    without drafts, with drafts)."""
    scale = (WIDTH - MARGIN - 36 - BARS_FROM) / max(drafts for *_, rows in parts for _, setups in rows for _, drafts in setups)
    for mode, ink in INK.items():
        out = [text(MARGIN, 36, title, ink["text"], 18, 600), text(MARGIN, 59, told, ink["quiet"]), *(key(at, words, ink) for at, words in enumerate(keys))]
        y = 138
        for at, (heading, bold, rows) in enumerate(parts):
            if at:
                out.append(line(y - 2.5, ink))
                y += 10
            if heading:
                out.append(text(MARGIN, y + 11, heading, ink["text"], 16, 600))
                y += 24
            for row, setups in rows:
                out.append(text(MARGIN, y + THICK + 6.5, row, ink["text"], 16, 600 if bold else 400))
                out += [bar(y + place * (THICK + 2), *setup, scale, colour, ink) for place, (colour, setup) in enumerate(zip(SETUPS, setups))]
                y += STEP
        height = y + 4
        with open(os.path.join(HERE, "..", "img", name + mode + ".svg"), "w") as file:
            file.write('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %d %d" width="%d" height="%d" role="img" font-family="%s">\n<title>%s</title>\n' % (WIDTH, height, WIDTH, height, FONT, title))
            file.write('<rect x="0.5" y="0.5" width="%d" height="%d" rx="8" fill="%s" stroke="%s"/>\n%s\n</svg>\n' % (WIDTH - 1, height - 1, ink["page"], ink["edge"], "\n".join(out)))


def main():
    os.makedirs(os.path.join(HERE, "..", "img"), exist_ok=True)
    told, setups = "DeepSeek-V4.1-Flash-1214, tokens a second, ", ("with drafts, one M5 Ultra", "with drafts, two M3 Ultra")

    def lowest_and_highest(rows):
        plain = [plain for _, both in rows for plain, _ in both]
        return whole(min(plain)), whole(max(plain))

    def one_chat(*kinds):
        return [[together(answers(run, *kinds), way) for way in ("plain", "drafted")] for run in ("m5-third-questions", "pair-third-questions")]

    kinds = [("Small edits to a file", one_chat("copy")), ("New code", one_chat("code")), ("Lists and tables", one_chat("lists")),
             ("Dutch and Spanish", one_chat("languages")), ("Thinking", one_chat("thinking")), ("Stories and letters", one_chat("stories"))]
    chart("one_chat", "Every kind of text comes faster. No word changes.", told + "one chat at a time",
          ("without drafts: %s to %s on both, whatever the text" % lowest_and_highest(kinds), "", *setups), [("", True, [("All 24 questions", one_chat())]), ("", False, kinds)])

    def two_chats(chats, *names):
        found = [[speeds(run, chats, way) for way in ("plain", "together")] for run in ("m5-third-several", "pair-third-several")]
        return [(name, [(plain[at], drafted[at]) for plain, drafted in found]) for at, name in enumerate(names)]

    parts = [("Two that think", two_chats(THINK, "nine coins", "train times")), ("One tells, one explains", two_chats(TELL, "a harbour town", "why bread rises")),
             ("Two that write code", two_chats(CODE, "Python", "TypeScript")), ("One writes code, one thinks", two_chats(BOTH, "Python", "a village school"))]
    chart("two_chats", "Two chats at once: the easier one gains more.", told + "for each of the two",
          ("without drafts: %s to %s each" % lowest_and_highest([row for _, rows in parts for row in rows]), "what one of them loses", *setups), [(heading, False, rows) for heading, rows in parts])


if __name__ == "__main__":
    main()
