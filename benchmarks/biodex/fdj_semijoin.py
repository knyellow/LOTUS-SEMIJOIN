"""Compare exhaustive refinement and first-witness stopping on the same BioDEX candidates."""

import argparse
import json
import math
import os
import tempfile
import time
from pathlib import Path

from fdj_filter import FILTER_ID, calibrate, score_article, select_candidates
from semijoin_pruning import article_digest, digest, output_lock, read_json, read_progress

DATASET_REVISION = "01a5dacdabd144a120af04931a11a99febd48432"
MODES = ("all", "first")


def write_new_json(path: Path, value: dict) -> None:
    """Publish a complete artifact without replacing any existing file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        temporary.write_text(payload, encoding="utf-8")
        os.link(temporary, path)
    finally:
        temporary.unlink()


def gold_rows(articles, reactions: list[str]) -> list[dict]:
    return [
        {
            "_qid": row["_qid"],
            "gold_matches": [i for i, label in enumerate(reactions) if label in row["reactions_list"]],
        }
        for row in articles.to_dict("records")
    ]


def prepare(args) -> None:
    if args.output.exists():
        raise ValueError("Candidate output already exists; choose a new path.")
    started = time.perf_counter()
    import semijoin_baseline as baseline

    reactions = baseline.LIVER_REACTIONS
    validation = baseline.load_articles(None, split="validation", revision=DATASET_REVISION)
    calibration_rows = gold_rows(validation, reactions)
    for row, text in zip(calibration_rows, validation["patient_description"]):
        row["scores"] = score_article(text, reactions)
    calibration = calibrate(calibration_rows, args.target_retention)

    articles = baseline.load_articles(args.n_articles, split=args.split, revision=DATASET_REVISION)
    if len(articles) != args.n_articles:
        raise ValueError(f"Requested {args.n_articles} {args.split} articles, found {len(articles)}.")
    rows = gold_rows(articles, reactions)
    for row, text in zip(rows, articles["patient_description"]):
        scores = score_article(text, reactions)
        row["candidates"] = select_candidates(scores, len(reactions), calibration["threshold"])
    candidates = {
        "filter": FILTER_ID,
        "dataset_revision": DATASET_REVISION,
        "split": args.split,
        "truncation_characters": baseline.TRUNCATION_LIMIT,
        "validation_input_sha256": article_digest(validation),
        "input_sha256": article_digest(articles),
        "reactions": reactions,
        "calibration": calibration,
        "articles": rows,
        "preparation_time_s": time.perf_counter() - started,
    }
    write_new_json(args.output, candidates)
    print(json.dumps({"calibration": calibration, **candidate_counts(candidates)}, indent=2))


def load_candidates(path: Path) -> dict:
    candidates = read_json(path)
    if (
        candidates["filter"] != FILTER_ID
        or candidates["dataset_revision"] != DATASET_REVISION
        or candidates["split"] not in ("test", "train")
    ):
        raise ValueError("Candidate artifact does not match this filter or dataset revision.")
    reactions, rows = candidates["reactions"], candidates["articles"]
    if not reactions or len(reactions) != len(set(reactions)) or not rows:
        raise ValueError("Candidate artifact must contain unique reaction labels and articles.")
    if [row["_qid"] for row in rows] != list(range(len(rows))):
        raise ValueError("Candidate artifact must list every original article in order.")
    for row in rows:
        for key in ("candidates", "gold_matches"):
            indices = row[key]
            if any(type(i) is not int or i not in range(len(reactions)) for i in indices):
                raise ValueError(f"Invalid reaction index in {key} for article {row['_qid']}.")
            if indices != sorted(set(indices)):
                raise ValueError(f"Reaction indices in {key} must be unique and in original label order.")
    return candidates


def candidate_counts(candidates: dict) -> dict:
    rows = candidates["articles"]
    possible = len(rows) * len(candidates["reactions"])
    kept = sum(len(row["candidates"]) for row in rows)
    missing = [
        row["_qid"]
        for row in rows
        if row["gold_matches"] and not set(row["candidates"]).intersection(row["gold_matches"])
    ]
    return {
        "unfiltered_pairs": possible,
        "candidate_pairs": kept,
        "pairs_removed_by_filter": possible - kept,
        "gold_positive_articles_without_candidate": len(missing),
        "gold_positive_articles_without_candidate_ids": missing,
    }


def check_records(candidates: dict, records: list[dict], mode: str, *, complete: bool = True) -> dict:
    if mode not in MODES:
        raise ValueError(f"Unsupported evaluation mode: {mode}")
    rows = {row["_qid"]: row for row in candidates["articles"]}
    seen = {}
    for record in records:
        qid = record["_qid"]
        if type(qid) is not int or qid not in rows or qid in seen:
            raise ValueError("Progress contains an unknown or repeated article ID.")
        order = rows[qid]["candidates"]
        results = record["pair_results"]
        calls = record["lm_calls"]
        if (
            not isinstance(results, list)
            or any(type(value) is not bool for value in results)
            or type(calls) is not int
            or calls != len(results)
            or calls > len(order)
        ):
            raise ValueError(f"Invalid pair results for article {qid}.")
        first = results.index(True) if True in results else None
        expected_calls = first + 1 if mode == "first" and first is not None else len(order)
        matched = candidates["reactions"][order[first]] if first is not None else None
        if calls != expected_calls or record["matched"] != matched:
            raise ValueError(f"Progress differs from the candidate order or stopping rule for article {qid}.")
        seen[qid] = record
    if complete and len(seen) != len(rows):
        raise ValueError("Evaluation is incomplete; resume the live run before reporting.")
    return seen


def evaluate_records(candidates: dict, records: list[dict], mode: str) -> dict:
    check_records(candidates, records, mode)
    selected = {record["_qid"] for record in records if record["matched"] is not None}
    gold = {row["_qid"] for row in candidates["articles"] if row["gold_matches"]}
    ranks = [record["pair_results"].index(True) + 1 for record in records if record["_qid"] in selected]
    tp, fp, fn = len(selected & gold), len(selected - gold), len(gold - selected)
    return {
        "selected_article_ids": sorted(selected),
        "llm_calls": sum(record["lm_calls"] for record in records),
        "mean_first_witness_rank": sum(ranks) / len(ranks) if ranks else None,
        "vs_labels": {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": tp / len(selected) if selected else 0.0,
            "recall": tp / len(gold) if gold else 0.0,
            "f1": 2 * tp / (len(selected) + len(gold)) if selected or gold else 0.0,
        },
    }


def replay_first(records: list[dict]) -> list[dict]:
    replay = []
    for record in records:
        results = record["pair_results"]
        prefix = results[: results.index(True) + 1] if True in results else results.copy()
        row = {key: value for key, value in record.items() if key != "time_s"}
        row.update(pair_results=prefix, lm_calls=len(prefix))
        replay.append(row)
    return replay


def run_manifest(candidates: dict, mode: str, baseline) -> dict:
    config = baseline.lm_config()
    return {
        "mode": mode,
        "candidates_sha256": digest(candidates),
        "llm": {
            "model": config["model"],
            "instruction": baseline.JOIN_INSTRUCTION,
            "temperature": config["temperature"],
            "max_tokens": config["max_tokens"],
            "workers": baseline.EARLY_WORKERS,
            "batch_size": config["max_batch_size"],
            "endpoint_sha256": digest(config.get("api_base") or os.environ.get("OPENAI_API_BASE")),
            "server_id": os.environ.get("LLM_SERVER_ID"),
        },
    }


def token_usage(lm, calls: int) -> dict | None:
    if not calls:
        return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    usage = lm.stats.physical_usage
    if not usage.total_tokens:
        return None
    return {
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "total_tokens": usage.total_tokens,
    }


def verify_summary(directory: Path, manifest: dict, records: list[dict], metrics: dict) -> dict:
    summary = read_json(directory / "summary.json")
    expected = {**metrics, "manifest_sha256": digest(manifest), "progress_sha256": digest(records)}
    if any(summary.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Summary does not match manifest or pair decisions for {directory}.")
    return summary


def run(args) -> None:
    started = time.perf_counter()
    import semijoin_baseline as baseline

    candidates = load_candidates(args.candidates)
    if baseline.PROMPT != "paper" or baseline.REACTION_SET != "liver":
        raise ValueError("This experiment requires PROMPT=paper and REACTION_SET=liver.")
    if (
        candidates["reactions"] != baseline.LIVER_REACTIONS
        or candidates["truncation_characters"] != baseline.TRUNCATION_LIMIT
    ):
        raise ValueError("Candidate artifact uses a different reaction panel or text prefix size.")
    manifest = run_manifest(candidates, args.mode, baseline)
    directory = args.output_dir
    directory.mkdir(parents=True, exist_ok=True)
    with output_lock(directory):
        manifest_path, progress_path = directory / "manifest.json", directory / "progress.jsonl"
        summary_path = directory / "summary.json"
        resumed = manifest_path.exists()
        if resumed:
            if read_json(manifest_path) != manifest:
                raise ValueError("Run directory belongs to different candidates or LLM settings.")
        else:
            if any(path.name != ".run.lock" for path in directory.iterdir()):
                raise ValueError("A new run directory must be empty.")
            write_new_json(manifest_path, manifest)

        prior = read_progress(progress_path, repair=not summary_path.exists())
        completed = check_records(candidates, prior, args.mode, complete=summary_path.exists())
        if summary_path.exists():
            metrics = evaluate_records(candidates, prior, args.mode)
            print(json.dumps(verify_summary(directory, manifest, prior, metrics), indent=2))
            return

        articles = baseline.load_articles(
            len(candidates["articles"]), split=candidates["split"], revision=DATASET_REVISION
        )
        if article_digest(articles) != candidates["input_sha256"]:
            raise ValueError("Loaded articles differ from the candidate input.")
        labels = gold_rows(articles, candidates["reactions"])
        if any(actual["gold_matches"] != row["gold_matches"] for actual, row in zip(labels, candidates["articles"])):
            raise ValueError("Candidate labels differ from the dataset annotations.")
        orders = {row["_qid"]: row["candidates"] for row in candidates["articles"]}
        needs_model = any(order for qid, order in orders.items() if qid not in completed)
        lm = baseline.configure(with_retriever=False) if needs_model else None
        evaluation_started = time.perf_counter()
        baseline.run_early_stop(
            articles,
            candidates["reactions"],
            lm,
            str(progress_path),
            reaction_orders=orders,
            stop_on_match=args.mode == "first",
            record_pair_results=True,
        )
        evaluation_time = time.perf_counter() - evaluation_started
        records = read_progress(progress_path, repair=False)
        metrics = evaluate_records(candidates, records, args.mode)
        elapsed = time.perf_counter() - started
        summary = {
            "manifest_sha256": digest(manifest),
            "progress_sha256": digest(records),
            **metrics,
            "resumed": resumed,
            "evaluation_time_s": None if resumed else evaluation_time,
            "run_time_s": None if resumed else elapsed,
            "total_with_preparation_time_s": None if resumed else candidates["preparation_time_s"] + elapsed,
            "usage": None if resumed else token_usage(lm, metrics["llm_calls"]),
        }
        write_new_json(summary_path, summary)
        print(json.dumps(summary, indent=2))


def completed_run(candidates: dict, directory: Path, mode: str) -> tuple[dict, list[dict], dict]:
    manifest = read_json(directory / "manifest.json")
    if manifest["mode"] != mode or manifest["candidates_sha256"] != digest(candidates):
        raise ValueError(f"Run {directory} must use the exact candidates and mode {mode}.")
    records = read_progress(directory / "progress.jsonl", repair=False)
    metrics = evaluate_records(candidates, records, mode)
    return manifest, records, verify_summary(directory, manifest, records, metrics)


def report(args) -> None:
    candidates = load_candidates(args.candidates)
    manifest, records, all_summary = completed_run(candidates, args.all_run, "all")
    replay = evaluate_records(candidates, replay_first(records), "first")
    replay.update(usage=None, evaluation_time_s=None, run_time_s=None, total_with_preparation_time_s=None)
    comparison = {
        "candidates_sha256": manifest["candidates_sha256"],
        "split": candidates["split"],
        "calibration": candidates["calibration"],
        "candidate_preparation_time_s": candidates["preparation_time_s"],
        **candidate_counts(candidates),
        "pairs_saved_by_early_stop": all_summary["llm_calls"] - replay["llm_calls"],
        "replay_selected_ids_match": all_summary["selected_article_ids"] == replay["selected_article_ids"],
        "all": all_summary,
        "replay_first": replay,
    }
    if args.first_run is not None:
        first_manifest, _, live = completed_run(candidates, args.first_run, "first")
        if manifest["llm"] != first_manifest["llm"]:
            raise ValueError("The all and first live runs must use the same LLM settings.")
        all_ids, first_ids = set(all_summary["selected_article_ids"]), set(live["selected_article_ids"])
        comparison.update(
            live_first=live,
            live_pairs_saved_by_early_stop=all_summary["llm_calls"] - live["llm_calls"],
            live_selected_ids_match=all_ids == first_ids,
            only_all_article_ids=sorted(all_ids - first_ids),
            only_live_first_article_ids=sorted(first_ids - all_ids),
        )
    write_new_json(args.output, comparison)
    print(json.dumps(comparison, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    preparation = commands.add_parser("prepare", help="Calibrate on validation and save a new candidate file.")
    preparation.add_argument("--split", choices=["test", "train"], default="test")
    preparation.add_argument("--n-articles", type=int, default=250)
    preparation.add_argument("--target-retention", type=float, default=1.0)
    preparation.add_argument("--output", type=Path, required=True)
    preparation.set_defaults(action=prepare)
    evaluation = commands.add_parser("run", help="Run or resume live pair evaluation.")
    evaluation.add_argument("--candidates", type=Path, required=True)
    evaluation.add_argument("--mode", choices=MODES, required=True)
    evaluation.add_argument("--output-dir", type=Path, required=True)
    evaluation.set_defaults(action=run)
    comparison = commands.add_parser("report", help="Replay early stopping and optionally compare a live first run.")
    comparison.add_argument("--candidates", type=Path, required=True)
    comparison.add_argument("--all-run", type=Path, required=True)
    comparison.add_argument("--first-run", type=Path)
    comparison.add_argument("--output", type=Path, required=True)
    comparison.set_defaults(action=report)
    args = parser.parse_args()
    if args.command == "prepare":
        if args.n_articles <= 0:
            parser.error("--n-articles must be positive.")
        if not math.isfinite(args.target_retention) or not 0 < args.target_retention <= 1:
            parser.error("--target-retention must be in (0, 1].")
    args.action(args)


if __name__ == "__main__":
    main()
