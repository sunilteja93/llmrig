import io
import tempfile
import unittest
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
from unittest.mock import patch

from _llmrig import cli


class BattleTests(unittest.TestCase):
    def setUp(self):
        self.models = [{"name": "small:latest"}, {"name": "big:latest"}]
        self.output = io.StringIO()
        self.responses = [{"done": True, "response": "first", "eval_count": 10,
                           "eval_duration": 1000000000},
                          {"done": True, "response": "second"}] * 4

    def battle(self, *args, votes=("a",)):
        import llmrig
        with patch.object(llmrig, "http_json", return_value=({"models": self.models}, {})), \
             patch.object(llmrig, "ollama_generate", side_effect=self.responses) as generate, \
             patch.object(llmrig, "running_model_details", return_value={"size_bytes": 2**30}), \
             patch("random.SystemRandom.shuffle", side_effect=lambda order: order.reverse()), \
             patch("builtins.input", side_effect=votes), \
             redirect_stdout(self.output), redirect_stderr(self.output):
            self.generate = generate
            return cli.main(["battle", "small", "big", *args])

    def test_blind_until_valid_vote(self):
        def votes():
            for vote in ("invalid", "A"):
                text = self.output.getvalue()
                self.assertIn("second", text)
                for hidden in ("small", "big", "tok/s", "GiB"):
                    self.assertNotIn(hidden, text)
                yield vote
        self.assertEqual(self.battle("--prompt", "hello", votes=votes()), 0)
        text = self.output.getvalue()
        self.assertIn("A: big | 10.0 tok/s | 1.00 GiB", text)
        self.assertIn("big (?): 1/1 wins", text)
        self.assertIn("speed unavailable", text)
        self.assertEqual([c.args[1:] for c in self.generate.call_args_list],
                         [("big", "hello", 4096, 512), ("small", "hello", 4096, 512)])

    def test_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "prompts.txt"
            path.write_text("alpha\n\nbeta\ngamma\ndelta\n", encoding="utf-8")
            self.assertEqual(self.battle("--prompts", str(path), votes=["tie", "s", "b", "q"]), 0)
        self.assertIn("2 votes | ties: 1 | 1 skipped", self.output.getvalue())
        self.assertIn("small (?): 1/2 wins (50.0%)", self.output.getvalue())

    def test_interactive(self):
        self.assertEqual(self.battle(votes=["try", "skip", ""]), 0)
        self.assertNotIn("big", self.output.getvalue())

    def test_missing_or_remote(self):
        self.models[0]["remote_host"] = "cloud"
        self.assertEqual(self.battle("--prompt", "private"), 1)
        self.generate.assert_not_called()
        self.models.pop()
        self.assertEqual(self.battle("--prompt", "private"), 1)
        self.generate.assert_not_called()

    def test_incomplete(self):
        self.responses[1] = {"done": False}
        self.assertEqual(self.battle("--prompt", "test", votes=[]), 1)
        self.assertIn("0 votes", self.output.getvalue())
        self.assertNotIn("first", self.output.getvalue())

    def test_duplicate_tags(self):
        with self.assertRaises(SystemExit), redirect_stderr(self.output):
            cli.main(["battle", "small", "small:latest"])

    def test_wide_terminal(self):
        from _llmrig.battle import _display
        with redirect_stdout(self.output), patch.object(self.output, "isatty", return_value=True), \
             patch("shutil.get_terminal_size") as size:
            size.return_value.columns = 120
            _display("left\nnext", "right")
        self.assertRegex(self.output.getvalue(), r"left +[|] right")
        self.assertIn("next", self.output.getvalue())
