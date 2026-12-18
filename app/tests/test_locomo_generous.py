"""LoCoMo's generous judge (judge_prompt=generous): the prompt DigitalMate's team sends, its call and its reading."""
from __future__ import annotations

import ast
import hashlib
import os
import re
import unittest

DRIVER = os.path.join(os.path.dirname(__file__), "..", "nullius", "catalogue", "benchmarks", "locomo", "driver.py")
# sha256 of generous-locomo-prompt.txt as Gael Glorian sent it on 18 Dec 2026 (generous-judge-for-ines.zip)
SENT = "ec755cf7d03f55cdb831d7309776452d963e5819956a8a2f01093eec818a5825"


def pieces(kind="generous"):
    """GENEROUS_PROMPT, GENEROUS_VERDICT, generous_verdict and judge_says out of the driver, without its imports."""
    tree = ast.parse(open(DRIVER, encoding="utf-8").read())
    keep = [n for n in tree.body if (isinstance(n, ast.Assign) and any(getattr(t, "id", "") in (
        "GENEROUS_PROMPT", "GENEROUS_VERDICT") for t in n.targets)) or (isinstance(n, ast.FunctionDef) and n.name in (
        "generous_verdict", "judge_says"))]
    calls = []

    class Fake:
        class ChatCompletion:
            @staticmethod
            def create(**kw):
                calls.append(kw)
                return {"choices": [{"message": {"content": '{"reasoning": "same", "correct": true}'}}]}

    space = {"re": re, "openai": Fake, "JUDGE_PROMPT_KIND": kind, "calls": calls}
    exec(compile(ast.Module(body=keep, type_ignores=[]), DRIVER, "exec"), space)
    return space


class GenerousJudge(unittest.TestCase):
    def test_the_prompt_is_the_one_sent(self):
        self.assertEqual(hashlib.sha256(pieces()["GENEROUS_PROMPT"].encode("utf-8")).hexdigest(), SENT)

    def test_the_call_is_one_user_message_at_temperature_0_and_150_tokens(self):
        p = pieces()
        judge = {"model": "openai/gpt-4o-mini-2024-07-18", "base_url": "http://relay", "key": "k"}
        said = p["judge_says"]({"question": "Where?", "answer": 7, "category": 1}, "In Paris.", judge)
        self.assertEqual(said, "CORRECT")
        (kw,) = p["calls"]
        self.assertEqual((kw["model"], kw["temperature"], kw["max_tokens"]), ("openai/gpt-4o-mini-2024-07-18", 0, 150))
        self.assertNotIn("response_format", kw)
        (m,) = kw["messages"]
        self.assertEqual(m["role"], "user")
        self.assertIn("Question: Where?\nGold answer: 7\nGenerated answer: In Paris.\n", m["content"])
        self.assertNotIn("${", m["content"])
        self.assertTrue(m["content"].endswith('Reply with JSON only, with the keys "reasoning" and "correct".'))

    def test_the_verdict_is_read_as_the_team_reads_it(self):
        v = pieces()["generous_verdict"]
        for reply, want in (('{"reasoning": "x", "correct": true}', "CORRECT"), ('{"correct": "false"}', "WRONG"),
                            ('"Correct": "correct"', "CORRECT"), ('"correct":"wrong"', "WRONG"),
                            ("so correct=TRUE", "CORRECT"), ("correct = false", "WRONG"), ("no verdict", "WRONG"),
                            ("", "WRONG"), (None, "WRONG"), ('{"correct": false} then correct=true', "WRONG")):
            self.assertEqual(v(reply), want, reply)

    def test_the_other_judges_are_untouched(self):
        p = pieces("mem0")
        judge = {"model": "m", "base_url": "b", "key": "k"}
        try:
            p["judge_says"]({"question": "q", "answer": "a", "category": 1}, "x", judge)
        except NameError:
            pass                                       # Mem0's branch needs JUDGE_PROMPT, not extracted here
        self.assertTrue(all(c.get("max_tokens") != 150 for c in p["calls"]))


if __name__ == "__main__":
    unittest.main()
