"""Offline checks for FDJ candidate retention, execution, and replay."""

import contextlib
import importlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pandas as pd
from test_semijoin_pruning import BENCHMARK, load_baseline

with patch.object(sys, "path", [str(BENCHMARK), *sys.path]):
    fdj_filter = importlib.import_module("fdj_filter")
    fdj = importlib.import_module("fdj_semijoin")
    fdj_upstream = importlib.import_module("fdj_upstream")


class TestFDJUpstreamThresholds(unittest.TestCase):
    def test_empty_cnf_has_no_thresholds_and_nonempty_cnf_uses_official_search(self):
        official = Mock(return_value={"score": 0.5})
        thresholds = fdj_upstream.thresholds_with_empty_cnf(official)
        samples = object()
        config = object()
        self.assertEqual(thresholds(samples, [], 100, 200, config), {})
        official.assert_not_called()
        self.assertEqual(thresholds(samples, ["score"], 100, 200, config), {"score": 0.5})
        official.assert_called_once_with(samples, ["score"], 100, 200, config)

    def test_upstream_selection_counts_exact_decimal_recall(self):
        config = Mock(target_recall=0.9)
        config.model_copy.side_effect = lambda *, update: SimpleNamespace(**update)

        def official_selector(samples, columns, exact_config, *args):
            return int((1 - exact_config.target_recall) * len(samples)), columns, args

        select = fdj_upstream.selection_with_exact_recall(official_selector)
        self.assertEqual(select(range(30), ["score"], config), (3, ["score"], ()))
        self.assertEqual(select(range(30), ["score"], config, [], 10), (3, ["score"], ([], 10)))
        self.assertEqual(config.target_recall, 0.9)

    def test_right_feature_instructions_insert_the_previous_output_type(self):
        feature_config = Mock(
            feature_extract_prompt_get_extract_operation="Extract from {column_name}.",
            feature_extract_prompt_get_extract_operation_col2=(
                "Extract from {column_name1}, after {column_name2}. {other_col_ops}\n"
                "Use {{\"task_description\": \"...\"}}."
            ),
        )
        feature_config.model_copy.side_effect = lambda *, update: SimpleNamespace(**update)
        config = Mock(feature_extract_config=feature_config)
        config.model_copy.side_effect = lambda *, update: SimpleNamespace(**update)
        messages = [{"role": "system", "content": "Join medical articles and reactions."}]
        model = object()

        def official_left_path(config, messages, feature_messages, column, model):
            return config.feature_extract_config.feature_extract_prompt_get_extract_operation.format(column_name=column)

        instructions = fdj_upstream.feature_instructions_with_output_format(official_left_path)
        self.assertEqual(instructions(config, messages, [], "article", model), "Extract from article.")
        previous = {"task_description": "Find {named findings}.", "output_format": "list[str]"}
        self.assertEqual(
            instructions(config, messages, [], "reaction", model, previous, "article"),
            'Extract from reaction, after article. task description: Find {named findings}., '
            'output format:list[str]\nUse {"task_description": "..."}.',
        )
        self.assertEqual(feature_config.feature_extract_prompt_get_extract_operation, "Extract from {column_name}.")

    def test_exhausted_structured_output_skips_the_feature(self):
        config = SimpleNamespace(verbose=False)
        upstream = Mock(return_value=None)
        instructions = fdj_upstream.feature_instructions_with_output_format(upstream)

        def official_design(config):
            return instructions(config, [], [], "article", None)

        self.assertIsNone(fdj_upstream.feature_design_with_extraction_fallback(official_design)(config))
        failed = Mock(side_effect=UnboundLocalError("local variable 'ordered_rules' referenced before assignment"))
        overview = fdj_upstream.feature_overview_with_empty_fallback(failed)
        self.assertEqual(overview(config), ({"features": {}}, []))

    def test_semantic_values_embed_scalar_text_and_fail_open_for_invalid_values(self):
        def official_validate(left, right):
            return left, right, 1.0 if not len(left) or not len(right) else None

        validate = fdj_upstream.semantic_values_with_scalar_text(official_validate)
        self.assertEqual(validate("hepatic failure", "acute liver failure"), (["hepatic failure"], ["acute liver failure"], None))
        right = ["liver dysfunction", "hepatitis"]
        self.assertEqual(validate(("liver failure",), right), (("liver failure",), right, None))
        self.assertEqual(validate(None, right), (None, right, 1.0))


class TestFDJFilter(unittest.TestCase):
    def test_candidate_filter_preserves_input_order_and_fails_open(self):
        reactions = ["Hepatic enzyme increased", "Hepatic failure"]
        scores = fdj_filter.score_article("Hepatic enzyme increased", reactions)
        self.assertGreater(scores[0], scores[1])
        self.assertEqual(fdj_filter.select_candidates(scores, len(reactions), scores[0]), [0])
        self.assertEqual(fdj_filter.select_candidates([0.2, 0.9, 0.4], 3, 0.2), [0, 1, 2])
        self.assertEqual(fdj_filter.select_candidates([0.0, 0.0], 2, 0.1), [])
        self.assertIsNone(fdj_filter.score_article("! @ #", reactions))
        self.assertEqual(fdj_filter.select_candidates(None, len(reactions), 1.0), [0, 1])

    def test_calibration_preserves_at_least_one_gold_label_per_article(self):
        rows = [
            {"scores": [0.2, 0.7], "gold_matches": [0, 1]},
            {"scores": [0.6, 0.9], "gold_matches": [0]},
            {"scores": [0.3, 0.8], "gold_matches": [0]},
            {"scores": None, "gold_matches": [1]},
            {"scores": [0.4, 0.8], "gold_matches": []},
        ]
        self.assertEqual(fdj_filter.calibrate(rows, 1.0)["threshold"], 0.3)
        self.assertEqual(fdj_filter.calibrate(rows, 0.75)["threshold"], 0.6)
        with self.assertRaises(ValueError):
            fdj_filter.calibrate(rows[-1:], 1.0)


class TestFDJSemijoin(unittest.TestCase):
    def setUp(self):
        self.candidates = {
            "reactions": ["A", "B", "C"],
            "articles": [
                {"_qid": 0, "candidates": [0, 1, 2], "gold_matches": [1]},
                {"_qid": 1, "candidates": [1], "gold_matches": []},
                {"_qid": 2, "candidates": [], "gold_matches": [2]},
                {"_qid": 3, "candidates": [0, 2], "gold_matches": []},
            ],
        }
        self.all_records = [
            {"_qid": 1, "matched": "B", "lm_calls": 1, "pair_results": [True], "time_s": 3.0},
            {"_qid": 0, "matched": "B", "lm_calls": 3, "pair_results": [False, True, True], "time_s": 1.0},
            {"_qid": 3, "matched": None, "lm_calls": 2, "pair_results": [False, False], "time_s": 2.0},
            {"_qid": 2, "matched": None, "lm_calls": 0, "pair_results": [], "time_s": 0.0},
        ]

    def test_replay_preserves_selected_articles_and_saves_only_after_first_match(self):
        all_metrics = fdj.evaluate_records(self.candidates, self.all_records, "all")
        replayed = fdj.replay_first(self.all_records)
        first_metrics = fdj.evaluate_records(self.candidates, replayed, "first")
        self.assertEqual(all_metrics["selected_article_ids"], [0, 1])
        self.assertEqual(all_metrics["selected_article_ids"], first_metrics["selected_article_ids"])
        self.assertEqual((all_metrics["llm_calls"], first_metrics["llm_calls"]), (6, 5))
        self.assertEqual(first_metrics["mean_first_witness_rank"], 1.5)
        expected_quality = {"tp": 1, "fp": 1, "fn": 1, "precision": 0.5, "recall": 0.5, "f1": 0.5}
        for metric, value in expected_quality.items():
            self.assertEqual(first_metrics["vs_labels"][metric], value)
        self.assertEqual({r["_qid"]: r["pair_results"] for r in replayed}[0], [False, True])
        self.assertTrue(all("time_s" not in record for record in replayed))
        self.assertEqual(self.all_records[1]["pair_results"], [False, True, True])

    def test_rejects_missing_duplicate_or_inconsistent_pair_records(self):
        for record_override in (
            {"_qid": 1},
            {"_qid": 99},
            {"matched": "C"},
            {"lm_calls": 2},
            {"pair_results": [False, 1, True]},
        ):
            with self.subTest(record_override=record_override), self.assertRaises(ValueError):
                records = [*self.all_records]
                records[1] = {**records[1], **record_override}
                fdj.evaluate_records(self.candidates, records, "all")
        with self.assertRaises(ValueError):
            fdj.evaluate_records(self.candidates, self.all_records[:-1], "all")

    def test_rejects_truncated_all_records_and_first_records_that_overrun(self):
        replayed = fdj.replay_first(self.all_records)
        with self.assertRaises(ValueError):
            fdj.evaluate_records(self.candidates, replayed, "all")
        with self.assertRaises(ValueError):
            fdj.evaluate_records(self.candidates, self.all_records, "first")

    def test_executor_modes_evaluate_same_candidates_until_configured_stop(self):
        baseline = load_baseline()
        articles = pd.DataFrame({"_qid": [0, 1, 2, 3], "patient_description": ["zero", "one", "two", "three"]})
        orders = {row["_qid"]: row["candidates"] for row in self.candidates["articles"]}
        decisions = {
            (record["_qid"], candidate): accepted
            for record in self.all_records
            for candidate, accepted in zip(orders[record["_qid"]], record["pair_results"])
        }

        def judge(_left, _right, left_ids, right_ids, *_args, **_kwargs):
            pair = left_ids[0], right_ids[0]
            return SimpleNamespace(join_results=[pair] if decisions[pair] else [])

        baseline.pairwise_join = Mock(side_effect=judge)
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            for mode, expected_calls in (("all", 6), ("first", 5)):
                with self.subTest(mode=mode):
                    progress = Path(directory) / f"{mode}.jsonl"
                    joined, calls = baseline.run_early_stop(
                        articles,
                        self.candidates["reactions"],
                        Mock(),
                        str(progress),
                        reaction_orders=orders,
                        stop_on_match=mode == "first",
                        record_pair_results=True,
                    )
                    self.assertEqual(calls, expected_calls)
                    self.assertEqual(joined["_qid"].tolist(), [0, 1])
                    records = [json.loads(line) for line in progress.read_text(encoding="utf-8").splitlines()]
                    self.assertEqual(fdj.evaluate_records(self.candidates, records, mode)["llm_calls"], calls)


class TestFDJCommandFlow(unittest.TestCase):
    def test_prepare_run_replay_and_live_comparison_share_candidate_artifact(self):
        baseline = load_baseline()
        baseline.PROMPT, baseline.REACTION_SET = "paper", "liver"
        baseline.LIVER_REACTIONS = ["Liver injury", "Hepatic failure", "Hepatitis"]
        validation = pd.DataFrame(
            [{"_qid": 0, "patient_description": "Liver injury", "reactions_list": ["Liver injury"]}]
        )
        test = pd.DataFrame(
            [
                {
                    "_qid": 0,
                    "patient_description": "Liver injury and hepatic failure and hepatitis.",
                    "reactions_list": ["Hepatic failure"],
                },
                {
                    "_qid": 1,
                    "patient_description": "The patient returned for follow-up.",
                    "reactions_list": ["Hepatic failure"],
                },
                {"_qid": 2, "patient_description": "Liver injury and hepatitis.", "reactions_list": []},
            ]
        )
        baseline.load_articles = Mock(
            side_effect=lambda n, *, split, revision: {"validation": validation, "test": test}[split][:n]
        )
        usage = SimpleNamespace(prompt_tokens=20, completion_tokens=5, total_tokens=25)
        baseline.configure = Mock(return_value=SimpleNamespace(stats=SimpleNamespace(physical_usage=usage)))

        def judge(_left, _right, left_ids, right_ids, *_args, **_kwargs):
            pair = left_ids[0], right_ids[0]
            return SimpleNamespace(join_results=[pair] if pair in {(0, 1), (0, 2)} else [])

        baseline.pairwise_join = Mock(side_effect=judge)

        def command(*arguments):
            with patch.object(sys, "argv", ["fdj_semijoin.py", *map(str, arguments)]):
                fdj.main()

        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict(sys.modules, {"semijoin_baseline": baseline}),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            root = Path(directory)
            candidates = root / "candidates.json"
            all_run, first_run = root / "all", root / "first"
            replay_report, live_report = root / "replay.json", root / "live.json"
            command("prepare", "--n-articles", 3, "--output", candidates)
            candidate_bytes = candidates.read_bytes()
            self.assertEqual(json.loads(candidate_bytes)["calibration"]["threshold"], 1.0)
            command("run", "--candidates", candidates, "--mode", "all", "--output-dir", all_run)
            self.assertEqual(baseline.pairwise_join.call_count, 5)

            command("report", "--candidates", candidates, "--all-run", all_run, "--output", replay_report)
            replay = json.loads(replay_report.read_text())
            self.assertEqual(replay["pairs_removed_by_filter"], 4)
            self.assertEqual(replay["pairs_saved_by_early_stop"], 1)
            self.assertEqual(replay["gold_positive_articles_without_candidate_ids"], [1])
            self.assertTrue(replay["replay_selected_ids_match"])
            self.assertEqual(replay["replay_first"]["selected_article_ids"], [0])
            self.assertIsNone(replay["replay_first"]["run_time_s"])
            self.assertEqual(baseline.pairwise_join.call_count, 5)

            command("run", "--candidates", candidates, "--mode", "first", "--output-dir", first_run)
            command(
                "report",
                "--candidates",
                candidates,
                "--all-run",
                all_run,
                "--first-run",
                first_run,
                "--output",
                live_report,
            )
            live = json.loads(live_report.read_text())
            self.assertTrue(live["live_selected_ids_match"])
            self.assertEqual(live["live_first"]["llm_calls"], 4)
            self.assertEqual(live["live_first"]["usage"]["total_tokens"], 25)
            self.assertEqual(baseline.pairwise_join.call_count, 9)
            self.assertEqual(baseline.configure.call_count, 2)
            self.assertEqual(
                [call.kwargs for call in baseline.load_articles.call_args_list],
                [
                    {"split": split, "revision": fdj.DATASET_REVISION}
                    for split in ["validation", "test", "test", "test"]
                ],
            )
            with self.assertRaises(FileExistsError):
                command("report", "--candidates", candidates, "--all-run", all_run, "--output", candidates)
            self.assertEqual(candidates.read_bytes(), candidate_bytes)

            resumed = root / "resumed-all"
            resumed.mkdir()
            (resumed / "manifest.json").write_bytes((all_run / "manifest.json").read_bytes())
            completed = next(row for row in fdj.read_progress(all_run / "progress.jsonl") if row["_qid"] == 0)
            (resumed / "progress.jsonl").write_text(json.dumps(completed) + "\n", encoding="utf-8")
            command("run", "--candidates", candidates, "--mode", "all", "--output-dir", resumed)
            summary = json.loads((resumed / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(baseline.pairwise_join.call_count, 11)
            self.assertEqual(summary["llm_calls"], 5)
            self.assertTrue(summary["resumed"])
            self.assertIsNone(summary["total_with_preparation_time_s"])
            command("run", "--candidates", candidates, "--mode", "all", "--output-dir", resumed)
            self.assertEqual(baseline.pairwise_join.call_count, 11)


class TestFDJUpstreamArtifacts(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        directory = stack.enter_context(tempfile.TemporaryDirectory())
        self.root = Path(directory)
        self.baseline = load_baseline()
        self.baseline.LIVER_REACTIONS = ["Liver injury", "Hepatic failure", "Hepatitis"]
        self.train = pd.DataFrame(
            [{"_qid": 0, "patient_description": "Train, with a newline\ncontinued.", "reactions_list": ["Hepatitis"]}]
        )
        self.test = pd.DataFrame(
            [
                {"_qid": 0, "patient_description": "First test article.", "reactions_list": ["Hepatic failure"]},
                {"_qid": 1, "patient_description": "Second test article.", "reactions_list": ["Liver injury"]},
                {"_qid": 2, "patient_description": "Third test article.", "reactions_list": []},
            ]
        )
        sources = {"train": self.train, "test": self.test}
        self.baseline.load_articles = Mock(side_effect=lambda n, *, split, revision: sources[split][:n])
        stack.enter_context(patch.dict(sys.modules, {"semijoin_baseline": self.baseline}))
        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        self.inputs = self.root / "biodex"
        self.upstream = self.root / "upstream"
        self.upstream.mkdir()
        self.output = self.root / "candidates.json"
        fdj.export_upstream(SimpleNamespace(output_dir=self.inputs, n_articles=3, n_train_articles=None))

    def write_upstream_result(self, pair_rows, *, candidate_pairs):
        pairs = self.upstream / "pairs.csv"
        pairs.write_text("_qid,reaction_index\n" + pair_rows, encoding="utf-8")
        config = self.upstream / "config.json"
        config.write_text("{}\n", encoding="utf-8")
        summary = {
            "upstream_commit": fdj.UPSTREAM_COMMIT,
            "portfolio_sha256": fdj.file_digest(self.inputs / "portfolio.json"),
            "files_sha256": fdj.read_json(self.inputs / "portfolio.json")["files_sha256"],
            "pairs_sha256": fdj.file_digest(pairs),
            "config_sha256": fdj.file_digest(config),
            "candidate_pairs": candidate_pairs,
            "target_recall": 0.9,
            "delta": 0.1,
            "min_train_pos": 250,
            "elapsed_s": 1.5,
        }
        (self.upstream / "summary.json").write_text(json.dumps(summary), encoding="utf-8")

    def import_result(self):
        fdj.import_upstream(SimpleNamespace(training=self.inputs, upstream_run=self.upstream, output=self.output))

    def test_exports_disjoint_splits_and_imports_sorted_candidates_including_empty_articles(self):
        portfolio = fdj.read_json(self.inputs / "portfolio.json")
        self.assertEqual(portfolio["dataset_revision"], fdj.DATASET_REVISION)
        self.assertEqual(portfolio["inputs"]["train"]["n_articles"], 1)
        self.assertEqual(portfolio["inputs"]["test"]["n_articles"], 3)
        for split, frame in (("train", self.train), ("test", self.test)):
            exported = pd.read_csv(self.inputs / f"{split}.csv")
            pd.testing.assert_frame_equal(exported, frame[["_qid", "patient_description"]])
        for filename, checksum in portfolio["files_sha256"].items():
            self.assertEqual(checksum, fdj.file_digest(self.inputs / filename))

        self.write_upstream_result("2,1\n0,2\n0,1\n", candidate_pairs=3)
        self.import_result()
        candidates = fdj.load_candidates(self.output)
        self.assertEqual(candidates["filter"], fdj.UPSTREAM_FILTER)
        self.assertEqual([row["candidates"] for row in candidates["articles"]], [[1, 2], [], [1]])
        self.assertEqual(fdj.candidate_counts(candidates)["gold_positive_articles_without_candidate_ids"], [1])
        self.assertEqual(candidates["calibration"]["target_recall"], 0.9)
        self.assertEqual(
            [call.kwargs for call in self.baseline.load_articles.call_args_list],
            [{"split": split, "revision": fdj.DATASET_REVISION} for split in ("train", "test", "test")],
        )

    def test_rejects_tampered_pairs_even_when_csv_is_well_formed(self):
        self.write_upstream_result("0,1\n", candidate_pairs=1)
        with (self.upstream / "pairs.csv").open("a", encoding="utf-8") as pairs:
            pairs.write("0,2\n")
        with self.assertRaisesRegex(ValueError, "does not match"):
            self.import_result()
        self.assertFalse(self.output.exists())

    def test_rejects_duplicate_pairs_even_when_manifest_digest_matches(self):
        self.write_upstream_result("0,1\n0,1\n", candidate_pairs=2)
        with self.assertRaisesRegex(ValueError, "duplicate FDJ pair"):
            self.import_result()
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
