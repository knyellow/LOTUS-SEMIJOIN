"""Regression coverage for the Stack Overflow input and E5-only live/replay profile."""

import contextlib
import importlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from tests.test_semijoin_pruning import BENCHMARK, load_baseline


class TestStackOverflowSemiJoin(unittest.TestCase):
    def setUp(self):
        self.baseline = load_baseline()
        self.lm = SimpleNamespace(n_calls=0)
        self.baseline.CascadeArgs = SimpleNamespace
        self.baseline.configure = Mock(return_value=self.lm)
        with patch.object(sys, "path", [str(BENCHMARK.parent), *sys.path]), patch.dict(
            sys.modules, {"biodex.semijoin_baseline": self.baseline}
        ):
            self.adapter = importlib.import_module("stackoverflow.semijoin")
            self.prepare = importlib.import_module("stackoverflow.prepare")
        self.proxy = self.adapter.proxy
        self.scoring = self.adapter.SCORING
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_visible_code_and_hidden_markup(self):
        text = self.prepare.question_text(
            " A title ",
            '<p>Visible</p><pre><code>if x &lt; limit:\n    print(x)</code></pre><script>hidden</script>'
            '<a href="private attribute">link</a>',
        )
        self.assertEqual(text, "A title\n\nVisible\n\nif x < limit:\n    print(x)\nlink")

    def test_gold_is_separate_and_report_times_both_live_pruning_policies(self):
        root, adapter, proxy = self.root, self.adapter, self.proxy
        tags = adapter.REACTION_SETS[adapter.REACTION_SET]
        posts = [
            {"question_id": "10", "text": "How do I iterate over a list?", "gold_tags": ["python"]},
            {"question_id": "20", "text": "How do I adjust a monitor mount?", "gold_tags": []},
        ]
        input_file = root / "input.json"
        input_file.write_text(json.dumps({"test": posts, "validation": posts[:1]}), encoding="utf-8")
        reference = root / "reference.json"
        proxy.save_json(reference, {"input_sha256": adapter.sha(input_file.read_bytes())})
        for context in (patch.object(adapter, "REFERENCE", reference), patch.dict(os.environ, STACK_INPUT=str(input_file))):
            context.start()
            self.addCleanup(context.stop)
        articles = adapter.load_articles(2, include_abstract=True)
        self.assertEqual(articles["proxy_text"].tolist(), articles["patient_description"].tolist())
        self.assertNotIn("python", articles.loc[0, "patient_description"])

        def stack_scores(split):
            frame = adapter.load_articles(None, split, include_abstract=True)
            return {
                "split": split,
                "scorer": {
                    "model": self.scoring.models["e5"],
                    "representation": self.scoring.representation,
                    "revision": adapter.MODEL_REVISIONS["e5"],
                    "chunking": {"tokenizers": {"e5": {"sha256": adapter.TOKENIZER_HASHES["e5"]}}},
                },
                "input_sha256": proxy.article_digest(frame, self.scoring.text_column),
                "chunks_sha256": proxy.digest(frame["proxy_text"].tolist()),
                "embedding_time_s": 0.1, "embedding_device": "cpu", "reactions": tags,
                "articles": [
                    {"_qid": i, "gold_matches": [0] if i == 0 else [],
                     "scores": [0.8 if i == 0 else 0.1] + [0.0] * (len(tags) - 1)}
                    for i in range(len(frame))
                ],
            }

        def pair(*args, **kwargs):
            qid, index, instruction = args[2][0], args[3][0], args[7]
            self.assertEqual(instruction, adapter.JOIN_INSTRUCTION)
            return SimpleNamespace(join_results=[(qid, index, None)] if qid == index == 0 else [])

        def full(frame, reactions, cascade, *, instruction=None):
            self.assertEqual(instruction, adapter.JOIN_INSTRUCTION)
            self.lm.n_calls += len(frame) * len(reactions)
            joined = frame.iloc[[0]].assign(reaction=tags[0])
            return frame.iloc[[0]], joined

        self.baseline.pairwise_join = Mock(side_effect=pair)
        self.baseline.semi_join = Mock(side_effect=full)
        for key, split in (("test3", "test"), ("test5", "test"), ("test5_retain_95", "test"),
                           ("validation5", "validation")):
            proxy.save_json(root / f"{key}.json", stack_scores(split))
        with self.assertRaises(ValueError):
            proxy.load_scores(root / "test3.json")  # BioDEX CLI rejects Stack Overflow scores.
        gpu_scores = root / "gpu-test.json"
        proxy.save_json(gpu_scores, {**stack_scores("test"), "embedding_device": "cuda:0"})
        command = ["semijoin.py", "verify-scores"]
        with patch.object(sys, "argv", [*command, str(gpu_scores), "test", "cuda:0"]):
            adapter.main()
        with patch.object(sys, "argv", [*command, str(root / "test3.json"), "test", "cuda:0"]):
            with self.assertRaisesRegex(ValueError, "score configuration"):
                adapter.main()
        with patch.object(sys, "argv", [*command, str(root / "test3.json"), "test"]):
            adapter.main()

        with contextlib.redirect_stdout(io.StringIO()):
            paths = []
            for number, mode in ((1, "full"), (2, "early")):
                output = root / f"experiment{number}"
                self.baseline.run_baselines(
                    2, mode, adapter.load_articles, adapter.REACTION_SET, tags,
                    adapter.PROMPT, str(output), instruction=adapter.JOIN_INSTRUCTION,
                )
                paths.append(output / self.baseline.LLM_MODEL.split("/")[-1] / "stackoverflow" / "tag" /
                             "n=2" / f"summary_{mode}.json")
            self.assertNotIn("vs_join_full", proxy.read_json(paths[1])["runs"]["early_stop"])
            calibration = root / "thresholds.json"
            proxy.calibrate_file(SimpleNamespace(scores=root / "validation5.json", output=calibration), scoring=self.scoring)
            runs = []
            for number, suffix, policy in ((3, "", "conservative"), (5, "", "conservative"),
                                           (5, "_retain_95", "retain_95")):
                name = f"{number}{suffix}"
                scores, output = root / f"test{name}.json", root / f"experiment{name}"
                proxy.run(SimpleNamespace(scores=scores, output_dir=output, experiment=number, threshold=None,
                                          calibration=calibration if number == 5 else None, policy=policy),
                          benchmark=adapter, scoring=self.scoring)
                runs.append((scores, output))
            replay, report = root / "replay.json", root / "comparison.json"
            proxy.replay(SimpleNamespace(scores=runs[0][0], source_dir=runs[0][1], threshold=None,
                                         calibration=calibration, policy="retain_95", output=replay), scoring=self.scoring)
            timers = {
                "experiment1_total_wall_s.txt": "100.00",
                "experiment2_total_wall_s.txt": "47.11",
                "experiment3_total_wall_s.txt": "41.23",
                "experiment5_preparation_wall_s.txt": "10.12",
                "experiment5_test_wall_s.txt": "28.23",
                "experiment5_retain_95_test_wall_s.txt": "24.11",
            }
            for name, seconds in timers.items():
                (root / name).write_text(seconds + "\n", encoding="utf-8")
            report_args = SimpleNamespace(scores=runs[0][0], runs=runs, baseline_summary=paths,
                                          replay=[replay], output=report, timing_root=root,
                                          require_both_pruning_policies=True)
            completed = root / "completed_experiments.log"
            completed.write_text("experiment1 completed\nexperiment2 completed\nexperiment3 completed\n",
                                 encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "requires experiment 5 completion"):
                proxy.report(report_args, benchmark=adapter, scoring=self.scoring)
            self.assertFalse(report.exists())
            with completed.open("a", encoding="utf-8") as stream:
                stream.write("experiment5 completed\n")
            with self.assertRaisesRegex(ValueError, "retain_95.*completion"):
                proxy.report(report_args, benchmark=adapter, scoring=self.scoring)
            with completed.open("a", encoding="utf-8") as stream:
                stream.write("experiment5_retain_95 completed\n")
            proxy.report(report_args, benchmark=adapter, scoring=self.scoring)
            report_args.runs = runs[:2]
            report_args.output = root / "missing-live-95.json"
            with self.assertRaisesRegex(ValueError, "one live experiment 5 result per validation policy"):
                proxy.report(report_args, benchmark=adapter, scoring=self.scoring)
            other_calibration = root / "other-thresholds.json"
            proxy.save_json(other_calibration, {**proxy.read_json(calibration), "validation_input_sha256": "different"})
            scores, _ = runs[-1]
            other_output = root / "other_live_95"
            proxy.run(SimpleNamespace(scores=scores, output_dir=other_output, experiment=5, threshold=None,
                                      calibration=other_calibration, policy="retain_95"),
                      benchmark=adapter, scoring=self.scoring)
            report_args.runs = [*runs[:2], (scores, other_output)]
            with self.assertRaisesRegex(ValueError, "same validation calibration"):
                proxy.report(report_args, benchmark=adapter, scoring=self.scoring)
            report_args.require_both_pruning_policies = False
            report_args.runs = runs[:1]
            report_args.output = root / "missing-live-5.json"
            proxy.report(report_args, benchmark=adapter, scoring=self.scoring)
        result = proxy.read_json(report)
        self.assertEqual(result["not_applicable_experiments"], [4])
        self.assertEqual(result["missing_experiments"], [])
        self.assertEqual(result["missing_pruning_policies"], [])
        self.assertEqual([row["threshold_source"]["policy"] for row in result["results"] if row["experiment"] == 5],
                         ["conservative", "retain_95", "retain_95"])
        self.assertEqual([row["lm_calls"] for row in result["results"]], [20, 11, 11, 1, 1, 1])
        self.assertEqual([row["preparation_wall_s"] for row in result["results"]], [0, 0, 0, 10.12, 10.12, None])
        self.assertEqual([row["test_wall_s"] for row in result["results"]], [100.0, 47.11, 41.23, 28.23, 24.11, None])
        self.assertEqual([row["first_use_wall_s"] for row in result["results"]], [100.0, 47.11, 41.23, 38.35, 34.23, None])
        self.assertTrue(all(row["vs_labels"]["f1"] == 1.0 for row in result["results"]))
        self.assertEqual(
            [row["panel_label_rank_precision"] for row in result["results"]],
            [dict(rp_at_5=1.0, rp_at_10=1.0, rp_at_20=1.0)] * 6,
        )
        expected_topk = {
            "5": dict(rank_precision=1.0, precision=0.2, recall=1.0, f1=0.3333),
            "10": dict(rank_precision=1.0, precision=0.1, recall=1.0, f1=0.1818),
            "20": dict(rank_precision=1.0, precision=0.05, recall=1.0, f1=0.0952),
        }
        self.assertEqual([row["panel_label_topk"] for row in result["results"]], [expected_topk] * 6)
        self.assertEqual(proxy.read_json(report_args.output)["missing_experiments"], [5])


if __name__ == "__main__":
    unittest.main()
