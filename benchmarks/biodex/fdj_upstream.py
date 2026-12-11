"""Run the pinned official FDJ through candidate selection, before pair verification."""

import argparse
import csv
import hashlib
import importlib
import json
import math
import os
import subprocess
import sys
import time
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

from fdj_llama import LlamaModel

UPSTREAM_COMMIT = "00fc9a0535e4efeae0125d7501a6d84a22c4d706"
EMBEDDING_MODEL = "intfloat/e5-base-v2"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: dict) -> None:
    def encode_native(item):
        if hasattr(item, "tolist"):
            return item.tolist()
        raise TypeError(f"Cannot serialize {type(item).__name__} in an FDJ artifact.")

    payload = json.dumps(value, indent=2, allow_nan=False, default=encode_native) + "\n"
    with path.open("x", encoding="utf-8") as stream:
        stream.write(payload)


def upstream_config(upstream_dir: Path) -> dict:
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=upstream_dir, text=True).strip()
    dirty = subprocess.run(["git", "diff", "--quiet", "HEAD"], cwd=upstream_dir, check=False).returncode
    if commit != UPSTREAM_COMMIT or dirty:
        raise ValueError(f"Use an unmodified official FDJ checkout pinned at {UPSTREAM_COMMIT}.")
    sys.path.insert(0, str(upstream_dir))
    return json.loads((upstream_dir / "base_conf.json").read_text(encoding="utf-8"))


def read_ids(path: Path, id_column: str, text_column: str) -> set[int]:
    with path.open(encoding="utf-8", newline="") as stream:
        rows = csv.DictReader(stream)
        if not {id_column, text_column}.issubset(rows.fieldnames or []):
            raise ValueError(f"{path.name} must contain {id_column} and {text_column}.")
        ids = set()
        for row in rows:
            id_value = int(row[id_column])
            if id_value < 0 or id_value in ids or not (row[text_column] or "").strip():
                raise ValueError(f"{path.name} must have unique nonnegative IDs and nonempty text.")
            ids.add(id_value)
    if not ids:
        raise ValueError(f"{path.name} is empty.")
    return ids


class CandidatesReady(Exception):
    def __init__(self, pairs):
        super().__init__("Official FDJ reached its final verification step.")
        self.pairs = pairs


def infer_candidates(feature_module, features, cnf, thresholds, config, models, percentiles):
    def take_candidates(*_args, pair_indexes_to_join=None, **_kwargs):
        raise CandidatesReady(pair_indexes_to_join)

    # Intercept the final verifier while retaining FDJ's feature scoring and
    # candidate selection. Use the same input fixes as discovery and calibration.
    generator = importlib.import_module("fdj.create_fd.generate_featurization_from_examples")
    with (
        patch.object(feature_module, "llm_join", take_candidates),
        patch.object(
            generator, "_filter_and_validate_pair_values",
            semantic_values_with_scalar_text(generator._filter_and_validate_pair_values),
        ),
    ):
        try:
            _, filtered = feature_module.infer_with_featurized_decomposition(
                features, cnf, thresholds, config, models, neg_perc_data=percentiles
            )
        except CandidatesReady as result:
            return sorted((int(qid), int(index)) for qid, index in result.pairs)
    if not filtered.empty:
        raise ValueError("Official FDJ returned candidates without reaching the expected verifier call.")
    return []


def learner_guard(upstream_labeler, max_pairs: int):
    pairs_seen = 0

    def label(*args, pair_indexes_to_join=None, **kwargs):
        nonlocal pairs_seen
        if not pair_indexes_to_join:
            raise RuntimeError(f"FDJ sampled {pairs_seen} distinct pairs without finding enough positives.")
        pairs_seen += len(pair_indexes_to_join)
        if pairs_seen > max_pairs:
            raise RuntimeError(f"FDJ exceeded the training-labeling limit of {max_pairs} pairs.")
        return upstream_labeler(*args, pair_indexes_to_join=pair_indexes_to_join, **kwargs)

    return label


def thresholds_with_empty_cnf(upstream_thresholds):
    def select(samples, columns, *args, **kwargs):
        # An empty conjunction accepts every pair and has no thresholds.
        # Upstream's threshold search cannot stack zero feature columns.
        return upstream_thresholds(samples, columns, *args, **kwargs) if columns else {}

    return select


class MissingFeatureInstructions(Exception):
    """FDJ exhausted extraction instruction generation for one feature."""


def feature_instructions_with_output_format(upstream_instructions):
    def instructions(config, messages, feature_messages, column, model, prev_feature=None, other_col=None):
        if prev_feature is not None:
            # The pinned FDJ inserts the left instruction into both slots of
            # this prompt. Render the right prompt with the actual output type
            # and delegate its generation and parsing to the single-column path.
            previous_operation = (
                f"task description: {prev_feature['task_description']}, "
                f"output format:{prev_feature['output_format']}"
            )
            feature_config = config.feature_extract_config
            prompt = feature_config.feature_extract_prompt_get_extract_operation_col2.format(
                column_name1=column, column_name2=other_col, other_col_ops=previous_operation,
            )
            # The single-column path calls str.format on the entire template.
            literal_prompt = prompt.replace("{", "{{").replace("}", "}}")
            corrected = feature_config.model_copy(update={
                "feature_extract_prompt_get_extract_operation": literal_prompt,
            })
            config = config.model_copy(update={"feature_extract_config": corrected})
        result = upstream_instructions(config, messages, feature_messages, column, model)
        if result is None:
            raise MissingFeatureInstructions
        return result

    return instructions


def feature_design_with_extraction_fallback(upstream_design):
    def design(config, *args, **kwargs):
        try:
            return upstream_design(config, *args, **kwargs)
        except MissingFeatureInstructions:
            if config.verbose:
                print("[FDJ] skipping feature with incomplete extraction instructions", flush=True)
            return None

    return design


def feature_overview_with_empty_fallback(upstream_overview):
    def overview(config, *args, **kwargs):
        try:
            result = upstream_overview(config, *args, **kwargs)
        except UnboundLocalError as error:
            # At the pinned commit, exhausting structured requests reaches the
            # parser with `ordered_rules` still unassigned.
            if "'ordered_rules'" not in str(error):
                raise
            result = None
        if result is None:
            if config.verbose:
                print("[FDJ] skipping feature discovery round with incomplete overview", flush=True)
            return {"features": {}}, []
        return result

    return overview


def semantic_values_with_scalar_text(upstream_validate):
    def validate(left, right):
        # FDJ's vectorized scorer expects collections of phrases. Singleton
        # wrapping prevents scalar text from being iterated character by character.
        if isinstance(left, str):
            left = [left]
        if isinstance(right, str):
            right = [right]
        try:
            return upstream_validate(left, right)
        except (AttributeError, TypeError):
            # Use the upstream missing-value score for malformed extractions.
            return left, right, 1.0

    return validate


def selection_with_exact_recall(upstream_selector):
    def select(samples, columns, config, *args):
        # For 30 positive examples, int((1 - 0.9) * 30) loses a case with
        # binary float arithmetic. Keep exact decimal arithmetic for the
        # upstream discovery selectors' integer allowance calculation.
        exact_target = Decimal(str(config.target_recall))
        return upstream_selector(samples, columns, config.model_copy(update={"target_recall": exact_target}), *args)

    return select


def run(args):
    run_started = time.perf_counter()
    config = upstream_config(args.upstream_dir)
    feature_overview = getattr(args, "feature_overview_prompt", None)
    if feature_overview is not None:
        prompt = feature_overview.read_text(encoding="utf-8")
        if not prompt.strip():
            raise ValueError("The FDJ feature overview prompt must not be empty.")
        config["feature_extract_config"]["feature_extract_prompt_get_all_logical_features"] = prompt
    input_files = {name: args.training / name for name in ("train.csv", "test.csv", "reactions.csv")}
    portfolio_path = args.training / "portfolio.json"
    portfolio = json.loads(portfolio_path.read_text(encoding="utf-8"))
    input_hashes = {name: sha256(path) for name, path in input_files.items()}
    expected_hashes = portfolio.get("files_sha256")
    if expected_hashes is not None and input_hashes != expected_hashes:
        raise ValueError("The input CSVs differ from the exported portfolio.")

    train_ids = read_ids(input_files["train.csv"], "_qid", "patient_description")
    test_ids = read_ids(input_files["test.csv"], "_qid", "patient_description")
    reactions = read_ids(input_files["reactions.csv"], "reaction_index", "reaction")
    max_train_pairs = len(train_ids) * len(reactions)
    if args.max_training_pairs is not None:
        max_train_pairs = min(max_train_pairs, args.max_training_pairs)
    config.update(
        left_table_path=str(input_files["train.csv"]),
        right_table_path=str(input_files["reactions.csv"]),
        left_col_name="patient_description",
        right_col_name="reaction",
        left_col_id="_qid",
        right_col_id="reaction_index",
        join_prompt=portfolio["join_prompt"],
        reasoning_model=args.reasoning_model,
        model=args.extraction_model,
        max_budget=None,
    )
    if args.min_train_pos is not None:
        config["min_train_pos"] = args.min_train_pos
    if args.no_train_neg is not None:
        config["no_train_neg"] = args.no_train_neg
    if not config["feature_extract_config"]["no_pos_examples_l2"] < config["min_train_pos"] <= max_train_pairs:
        raise ValueError("Training must supply more positives than the official feature-discovery sample size.")
    if not config["feature_extract_config"]["no_neg_examples_l2"] < config["no_train_neg"]:
        raise ValueError("Training must reserve negatives for official threshold selection.")
    if max_train_pairs < 100 or config["min_train_pos"] + config["no_train_neg"] > len(train_ids) * len(reactions):
        raise ValueError("The training cross product is too small for the configured official sampling sizes.")

    # The Llama server runs separately. Leave its GPU allocation available by
    # keeping the official SentenceTransformer embedding backend on CPU here.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    api_key = os.environ.get("HOSTED_VLLM_API_KEY")
    reasoning = LlamaModel(args.reasoning_model, args.llm_api_base, api_key, args.llm_workers, args.timeout)
    extraction = LlamaModel(args.extraction_model, args.llm_api_base, api_key, args.llm_workers, args.timeout)
    preflight_at = time.perf_counter()
    extraction.preflight()
    if reasoning.name != extraction.name:
        reasoning.preflight()
    preflight_time = time.perf_counter() - preflight_at
    if args.check_models:
        print("Llama endpoint passed JSON output and Yes/No log-probability checks.")
        return

    fdj = importlib.import_module("fdj")
    feature_module = importlib.import_module("fdj.create_fd.get_join_features")
    generator = importlib.import_module("fdj.create_fd.generate_featurization_from_examples")
    prep_module = importlib.import_module("fdj.utils.prep_data")
    api = importlib.import_module("fdj.utils.llm_utils")
    train_config = fdj.JoinConfing.model_validate(config)
    test_config = train_config.model_copy(update={"left_table_path": str(input_files["test.csv"])})
    args.output_dir.mkdir(parents=True, exist_ok=False)
    config_path = args.output_dir / "config.json"
    write_json(
        config_path,
        {
            "upstream_commit": UPSTREAM_COMMIT,
            "training": train_config.model_dump(mode="json"),
            "candidate_inference": test_config.model_dump(mode="json"),
            "embedding_model": args.embedding_model,
            "embedding_device": "cpu",
            "llm_backend": "llama_cpp",
            "llm_endpoint_sha256": hashlib.sha256(args.llm_api_base.encode()).hexdigest(),
            "llm_workers": args.llm_workers,
            "max_training_pairs": max_train_pairs,
        },
    )
    models = api.Models(
        reasoning=reasoning,
        extraction=extraction,
        embedding=api.EmbeddingModel(args.embedding_model, verbose=train_config.verbose),
    )

    started = time.perf_counter()
    bounded_labeling = learner_guard(prep_module.llm_join, max_train_pairs)
    select_thresholds = thresholds_with_empty_cnf(feature_module.get_thresholds)
    with (
        patch.object(prep_module, "llm_join", bounded_labeling),
        patch.object(feature_module, "get_thresholds", select_thresholds),
        patch.object(
            generator, "get_feature_instructions",
            feature_instructions_with_output_format(generator.get_feature_instructions),
        ),
        patch.object(
            generator, "design_ops_for_feature", feature_design_with_extraction_fallback(generator.design_ops_for_feature),
        ),
        patch.object(
            generator, "get_featurization_descriptions",
            feature_overview_with_empty_fallback(generator.get_featurization_descriptions),
        ),
        patch.object(
            generator, "_filter_and_validate_pair_values",
            semantic_values_with_scalar_text(generator._filter_and_validate_pair_values),
        ),
        patch.object(
            feature_module, "get_cols_to_use_conjunctive",
            selection_with_exact_recall(feature_module.get_cols_to_use_conjunctive),
        ),
        patch.object(
            feature_module, "get_cols_to_use_disjunctive",
            selection_with_exact_recall(feature_module.get_cols_to_use_disjunctive),
        ),
    ):
        features, thresholds, cnf, stats, percentiles = fdj.get_featurized_decomposition(train_config, models)
    inferred_at = time.perf_counter()
    pairs = infer_candidates(feature_module, features, cnf, thresholds, test_config, models, percentiles)
    finished = time.perf_counter()
    if len(pairs) != len(set(pairs)) or any(qid not in test_ids or ix not in reactions for qid, ix in pairs):
        raise ValueError("Official FDJ returned duplicate candidates or IDs outside the test portfolio.")

    pairs_path = args.output_dir / "pairs.csv"
    with pairs_path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("_qid", "reaction_index"))
        writer.writerows(pairs)
    summary = {
        "upstream_commit": UPSTREAM_COMMIT,
        "portfolio_sha256": sha256(portfolio_path),
        "files_sha256": input_hashes,
        "pairs_sha256": sha256(pairs_path),
        "config_sha256": sha256(config_path),
        "reasoning_model": args.reasoning_model,
        "extraction_model": args.extraction_model,
        "embedding_model": args.embedding_model,
        "embedding_device": "cpu",
        "llm_backend": "llama_cpp",
        "max_training_pairs": max_train_pairs,
        "min_train_pos": train_config.min_train_pos,
        "no_train_neg": train_config.no_train_neg,
        "target_recall": train_config.target_recall,
        "delta": train_config.delta,
        "random_seed": train_config.random_seed,
        "training_pairs_sampled": stats["no_total_sampled"],
        "candidate_pairs": len(pairs),
        "training_time_s": inferred_at - started,
        "candidate_time_s": finished - inferred_at,
        "elapsed_s": finished - run_started,
        "preflight_time_s": preflight_time,
        "selected_features": features,
        "rules": stats["all_rules_dict"],
        "thresholds": {column: float(value) for column, value in thresholds.items()},
        "cnf": cnf,
        "usage": models.usage(),
    }
    write_json(args.output_dir / "summary.json", summary)
    print(f"Official FDJ kept {len(pairs)} candidates in {pairs_path}.", flush=True)


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return parsed


def positive_timeout(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError("expected a positive finite timeout in seconds")
    return parsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream-dir", type=Path, required=True)
    parser.add_argument("--training", type=Path, required=True, help="Directory containing the exported FDJ portfolio.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--max-training-pairs", type=positive_int, help="Optional ceiling on training pairs sent to the Llama server."
    )
    parser.add_argument(
        "--min-train-pos", type=positive_int, help="Override the official default of 250 positive pairs."
    )
    parser.add_argument(
        "--no-train-neg", type=positive_int, help="Override the official default of 1,500 negative pairs."
    )
    parser.add_argument(
        "--feature-overview-prompt", type=Path,
        help="Optional UTF-8 replacement for the FDJ feature proposal template. Retain {additional_instructions} for discovery guidance.",
    )
    model = os.environ.get("LLM_MODEL", "").removeprefix("hosted_vllm/")
    parser.add_argument("--llm-api-base", default=os.environ.get("LLM_API_BASE"), help="Llama server URL ending in /v1.")
    parser.add_argument("--reasoning-model", default=model, help="Llama server model ID for feature design.")
    parser.add_argument("--extraction-model", default=model, help="Llama server model ID for labels and extractions.")
    parser.add_argument("--embedding-model", default=EMBEDDING_MODEL, help="Local SentenceTransformer model ID or path.")
    parser.add_argument("--llm-workers", type=positive_int, default=4, help="Concurrent chat requests to the server.")
    parser.add_argument("--timeout", type=positive_timeout, default=120.0, help="Per-request client timeout in seconds.")
    parser.add_argument("--check-models", action="store_true", help="Test JSON and log probabilities without learning.")
    args = parser.parse_args()
    if not (args.llm_api_base and args.reasoning_model and args.extraction_model):
        parser.error("Set LLM_API_BASE and LLM_MODEL for the Llama server, or pass the endpoint and model IDs explicitly.")
    if args.embedding_model.casefold() == "azure":
        parser.error("Use a local SentenceTransformer embedding model.")
    if args.output_dir.exists() and not args.check_models:
        parser.error("Output directory already exists; choose a new path.")
    try:
        run(args)
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"FDJ failed: {error}\n")


if __name__ == "__main__":
    main()
