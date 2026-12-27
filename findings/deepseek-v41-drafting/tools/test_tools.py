"""The two measuring scripts against a pretend server. It makes up words from the question and the seed, one at a time or, when it
"drafts", several at once. The scripts have to find its answers the same, and to notice when it changes one word.

    python3 test_tools.py      (some seconds; no model, no GPU, a port on this computer only)
"""

import contextlib
import http.server
import io
import json
import os
import random
import re
import tempfile
import threading
import time
import unittest

import asking
import one_chat
import several_chats

WORDS = "bread river lamp and the a boat sings . softly \n\n under window ``` seven } old red again while".split(" ")


class Pretend(http.server.BaseHTTPRequestHandler):
    lie_at = None  # change a word of the drafted answer to the request with this seed
    refuses = None  # a field that this server does not know and does not take

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.refuses in body:
            self.send_response(400)
            self.end_headers()
            self.wfile.write(json.dumps({"error": {"message": "unknown field " + self.refuses}}).encode())
            return
        plain = body.pop("logprobs", False)
        dice = random.Random(json.dumps(body, sort_keys=True))  # the same request, the same words
        words = [dice.choice(WORDS) + " " for _ in range(dice.randrange(20, 50))]
        if not plain and body.get("seed") == self.lie_at is not None:
            words[len(words) // 2] = "wrong "
        thoughts = len(words) // 3 if body.get("enable_thinking") else 0
        ended = "stop"
        if len(words) > body["max_tokens"]:
            words, ended = words[: body["max_tokens"]], "length"
        pieces = [{"reasoning_content": word} if at < thoughts else {"content": word} for at, word in enumerate(words)]
        if body.get("tools"):
            ended = "tool_calls"
            pieces = pieces[:3] + [{"tool_calls": [{"index": 0, "function": {"name": "read_file"}}]}, {"tool_calls": [{"index": 0, "function": {"arguments": '{"path": "%d"}' % dice.randrange(99)}}]}]
        for stop in body.get("stop") or []:
            said = "".join(piece.get("content", "") for piece in pieces)
            if stop in said:
                pieces, ended = pieces[:thoughts] + [{"content": said[: said.index(stop)]}], "stop"
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        with contextlib.suppress(BrokenPipeError, ConnectionResetError):  # (somebody hung up)
            at = 0
            while at < len(pieces):
                time.sleep(0.001 if plain else 0.0012)
                together = 1 if plain else random.randrange(1, 7)
                for piece in pieces[at : at + together]:
                    self.tell({"choices": [{"delta": piece}]})
                at += together
            self.tell({"choices": [{"delta": {}, "finish_reason": ended}]})
            self.tell({"choices": [], "usage": {"prompt_tokens": len(json.dumps(body["messages"])) // 4, "completion_tokens": len(pieces)}})
            self.wfile.write(b"data: [DONE]\n\n")

    def tell(self, event):
        self.wfile.write(b"data: " + json.dumps(event).encode() + b"\n\n")
        self.wfile.flush()

    def log_message(self, *_):
        pass


class TheScripts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Pretend)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.url = "http://127.0.0.1:%d/v1" % cls.server.server_address[1]
        cls.folder = tempfile.TemporaryDirectory()
        asking.Server.second = 0.01

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.folder.cleanup()

    def run_script(self, script, *arguments, lie_at=None):
        """What it says, its exit code, the lines of its file."""
        Pretend.lie_at, out, said = lie_at, os.path.join(self.folder.name, "%f.jsonl" % time.time()), io.StringIO()
        with contextlib.redirect_stdout(said):
            code = script.main([*arguments, self.url, "--model", "pretend", "--out", out])
        if not os.path.exists(out):  # it stopped before the first question
            return said.getvalue(), code, []
        with open(out) as file:
            return said.getvalue(), code, [json.loads(line) for line in file]

    def test_one_chat_at_a_time(self):
        sets = "questions,limits,stops,tools,pictures,turns,beside,hang-up,long"
        said, code, lines = self.run_script(one_chat, "--sets", sets, "--long", "3000,9000")
        self.assertEqual(code, 0, said)
        self.assertEqual(len(lines), 2 * (24 + 10 + 8 + 4 + 4 + 8 + 4) + 8 + 3)
        self.assertTrue(all(line["same_words_as_alone"] for line in lines if "same_words_as_alone" in line))
        seconds = {arm: sum(line["write_s"] for line in lines if line["set"] == "questions" and line["arm"] == arm) for arm in ("plain", "drafted")}
        self.assertLess(seconds["drafted"], seconds["plain"])

    def test_several_chats(self):
        said, code, lines = self.run_script(several_chats, "speed", "--turns", "1", "--front", "600")
        self.assertEqual((code, len(lines)), (0, 2 * 17), said)
        said, code, lines = self.run_script(several_chats, "come-and-go", "--days", "4")
        self.assertEqual(code, 0, said)
        self.assertTrue(lines and all(line["same_words_as_alone"] for line in lines))

    def test_one_other_word_is_noticed(self):
        said, code, _ = self.run_script(one_chat, "--only", "coins-1,market-3", lie_at=3)
        self.assertEqual(code, 1)
        self.assertIn("market-3: DIFFERENT, the answer differs at character", said)
        self.assertIn("coins-1: the same words", said)
        said, code, _ = self.run_script(several_chats, "speed", "--turns", "1", "--groups", "2", lie_at=201)
        self.assertEqual(code, 1)
        self.assertIn("code b, turn 1: DIFFERENT", said)

    def test_a_server_that_is_not_there(self):
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            code = one_chat.main(["http://127.0.0.1:9/v1", "--model", "nobody", "--out", os.devnull])
        self.assertEqual(code, 2)
        self.assertIn("does not answer", said.getvalue())

    def test_a_server_that_refuses_a_field_says_which_one(self):
        self.addCleanup(setattr, Pretend, "refuses", None)
        for field, instead in (("enable_thinking", ("--think", "{}", "--no-think", "{}")), ("logprobs", ("--plain", "{}"))):
            Pretend.refuses = field
            said, code, lines = self.run_script(one_chat, "--only", "coins-1")
            self.assertEqual((code, lines), (2, []))
            self.assertIn("the server refuses the request (HTTP 400)", said)
            self.assertIn("unknown field " + field, said)
            said, code, lines = self.run_script(one_chat, "--only", "coins-1", *instead)
            self.assertEqual((code, len(lines)), (0, 2), said)
        Pretend.refuses = "tools"  # only some questions have this one
        said, code, _ = self.run_script(one_chat, "--sets", "tools")
        self.assertEqual(code, 1)
        self.assertIn("tools-read: NO ANSWER, the server refuses the request (HTTP 400)", said)

    def test_no_word_of_a_question_or_an_answer_is_written_down(self):
        _, _, lines = self.run_script(one_chat, "--sets", "questions,tools")
        _, _, more = self.run_script(several_chats, "speed", "--turns", "1")
        short = re.compile(r"[a-z0-9_ +-]{0,40}")  # names, hashes, ends: never a sentence
        for line in lines + more:
            for value in line.values():
                if isinstance(value, str):
                    self.assertRegex(value, short)
                    self.assertTrue(short.fullmatch(value), value)
                    self.assertNotIn("sings", value)


if __name__ == "__main__":
    unittest.main()
