"""Regression coverage for Ollama benchmark context consistency and evidence."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import llmrig


class BenchmarkContextTests(unittest.TestCase):
    def benchmark(self, requested, reported):
        events = []
        response = {
            "response": "391",
            "eval_count": 40,
            "eval_duration": 1_000_000_000,
            "prompt_eval_count": 10,
            "prompt_eval_duration": 500_000_000,
            "total_duration": 2_000_000_000,
        }

        def generate(host, model, prompt, context, num_predict, **kwargs):
            events.append(("generate", context, prompt))
            return response

        def resident(host, model):
            events.append(("resident",))
            return {"context_length": reported} if reported is not None else {}

        def memory():
            events.append(("memory",))
            return {"swap_used_gib": len(events)}

        def unload(host, model):
            events.append(("unload",))
            return True

        stdout = io.StringIO()
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(
            llmrig, "ensure_ollama_service", return_value=True
        ), mock.patch.object(
            llmrig, "isolate_ollama_for_benchmark", return_value=[]
        ), mock.patch.object(
            llmrig, "ollama_generate", side_effect=generate
        ), mock.patch.object(
            llmrig, "unload_ollama_model", side_effect=unload
        ), mock.patch.object(
            llmrig, "memory_snapshot", side_effect=memory
        ), mock.patch.object(
            llmrig, "running_model_details", side_effect=resident
        ), mock.patch.object(
            llmrig, "shareable_hardware_profile", return_value={}
        ), mock.patch.object(
            llmrig, "shareable_ollama_info", return_value={}
        ), contextlib.redirect_stdout(stdout):
            result = llmrig.run_benchmark(
                "qwen3.8:27b-mlx", requested, 2, output_dir=Path(directory)
            )
            persisted = json.loads(Path(result["files"]["json"]).read_text(encoding="utf-8"))
            markdown = Path(result["files"]["markdown"]).read_text(encoding="utf-8")
        return result, events, persisted, markdown, stdout.getvalue()

    def test_context_is_preserved_in_every_request(self):
        for context in (4096, 8192, 16384, 32768, 65536, 131072):
            with self.subTest(context=context):
                result, events, persisted, markdown, stdout = self.benchmark(context, context)
                calls = [event for event in events if event[0] == "generate"]
                self.assertEqual(len(calls), 3 + len(llmrig.SMOKE_TESTS))
                self.assertTrue(all(event[1] == context for event in calls))
                self.assertEqual(result["context"], context)
                self.assertEqual(result["running_model"]["context_length"], context)
                self.assertEqual(persisted["context_verification"], "matched")
                self.assertEqual(result["warnings"], [])
                self.assertIn("verification: matched", stdout)
                self.assertIn("full context capacity", markdown)

    def test_runtime_and_memory_are_sampled_before_smoke_tests(self):
        result, events, _, _, _ = self.benchmark(65536, 65536)
        self.assertEqual([event[0] for event in events[:7]],
                         ["memory", "generate", "generate", "generate",
                          "resident", "memory", "generate"])
        self.assertEqual(result["memory_after"], {"swap_used_gib": 6})
        self.assertEqual(events[-2:], [("unload",), ("memory",)])

    def test_mismatch_and_unknown_are_visible_in_all_reports(self):
        for reported, expected in ((32768, "mismatch"), (None, "unknown"),
                                   (0, "unknown"), ("65536", "unknown"),
                                   (True, "unknown")):
            with self.subTest(reported=reported):
                result, _, persisted, markdown, stdout = self.benchmark(65536, reported)
                self.assertEqual(persisted["context_verification"], expected)
                self.assertEqual(len(result["warnings"]), 1)
                warning = result["warnings"][0]
                self.assertIn(warning, markdown)
                self.assertIn(warning, stdout)
                passport = llmrig.passport_from_benchmark_result(result).to_dict()
                self.assertIn(warning, passport["measurement"]["warnings"])
                self.assertEqual(llmrig.validate_passport(passport), [])


if __name__ == "__main__":
    unittest.main()
