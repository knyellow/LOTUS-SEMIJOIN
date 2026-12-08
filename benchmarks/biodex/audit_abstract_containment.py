"""Reproduce the exact BioDEX abstract-in-LLM-input check without LOTUS or model imports."""

import argparse
import ast
import csv
import hashlib
import json
from pathlib import Path

DATASET = "BioDEX/BioDEX-Reactions"
REVISION = "01a5dacdabd144a120af04931a11a99febd48432"
PARQUETS = {
    "test": [("data/test-00000-of-00001-2449439e9130546c.parquet",
              "7ea93550ba12993ad87d47d0afd665574d42ec14218bca1bfdba13fe3d4ff749")],
    "validation": [("data/validation-00000-of-00001-3dc2d02bd07059cb.parquet",
                    "be182d779b1c7ac89ac532b7b192b14b337481e35c849d158a71910601507b17")],
    "train": [
        ("data/train-00000-of-00002-3a4af29b480220dc.parquet",
         "3beb668b7cb28ecdad08c26fc5c1b5e1ddde9a54d63702e0e00acbf86a7ea022"),
        ("data/train-00001-of-00002-91a4d2de97566883.parquet",
         "732db0acb1e93f3c95619074be0aa89160bdfb37be5227bf4376f875da211640"),
    ],
}
EXPECTED_ROWS = {"test": 4249, "validation": 2886, "train": 11543}
REFERENCE = Path(__file__).parent / "evidence" / "abstract_containment"


def file_sha256(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def baseline_settings() -> tuple[int, dict]:
    # Read the existing literal settings without importing LOTUS, torch, or datasets.
    source = Path(__file__).with_name("semijoin_baseline.py").read_text(encoding="utf-8")
    names = {"TRUNCATION_LIMIT", "LIVER_REACTIONS", "HAEMATOLOGIC_REACTIONS"}
    values = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in names:
                    values[target.id] = ast.literal_eval(node.value)
    limit = values["TRUNCATION_LIMIT"]
    if type(limit) is not int or limit <= 0:
        raise ValueError("The baseline truncation limit must be a positive integer.")
    return limit, {"liver": values["LIVER_REACTIONS"], "haematologic": values["HAEMATOLOGIC_REACTIONS"]}


def check_article(row: dict, qid: int, limit: int, panels: dict) -> dict:
    abstract, full = row["abstract"] or "", row["fulltext_processed"] or ""
    has_abstract, has_fulltext = bool(abstract.strip()), bool(full.strip())
    start = full.find(abstract) if has_abstract else -1
    contained = has_abstract and abstract in full[:limit]
    if not has_abstract:
        status = "empty_abstract"
    elif not has_fulltext:
        status = "empty_fulltext"
    elif start == -1:
        status = "not_found_in_fulltext"
    elif not contained:
        status = "outside_prefix"
    else:
        status = "contained"
    labels = {label.strip() for label in (row["reactions"] or "").split(",")}
    return {
        "_qid": qid,
        "pmid": row["pmid"],
        "abstract_characters": len(abstract),
        "fulltext_characters": len(full),
        "has_abstract": has_abstract,
        "has_fulltext": has_fulltext,
        "exact_prefix": contained,
        "exact_full": has_abstract and start >= 0,
        "abstract_start": start if start >= 0 else None,
        "abstract_end_exclusive": start + len(abstract) if start >= 0 else None,
        "status": status,
        **{f"{name}_positive": bool(labels.intersection(reactions)) for name, reactions in panels.items()},
    }


def summarize(rows: list[dict], limit: int) -> dict:
    starts = [row["abstract_start"] for row in rows if row["exact_full"]]
    ends = [row["abstract_end_exclusive"] for row in rows if row["exact_full"]]
    return {
        "n_articles": len(rows),
        "n_empty_abstract": sum(not row["has_abstract"] for row in rows),
        "n_empty_fulltext": sum(not row["has_fulltext"] for row in rows),
        "n_abstract_over_limit": sum(row["abstract_characters"] > limit for row in rows),
        "exact_prefix": sum(row["exact_prefix"] for row in rows),
        "exact_full": sum(row["exact_full"] for row in rows),
        "n_not_contained": sum(not row["exact_prefix"] for row in rows),
        "n_full_but_not_prefix": sum(row["exact_full"] and not row["exact_prefix"] for row in rows),
        "max_abstract_characters": max((row["abstract_characters"] for row in rows), default=0),
        "min_abstract_start": min(starts, default=None),
        "max_abstract_start": max(starts, default=None),
        "max_abstract_end_exclusive": max(ends, default=None),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split", choices=PARQUETS, default="test")
    parser.add_argument("--parquet", type=Path, action="append", help="Use local files in the pinned shard order.")
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument(
        "--check-reference", action="store_true", help="Compare the summary and CSV hash to the committed evidence."
    )
    args = parser.parse_args()
    destination = args.output_dir.resolve()
    if REFERENCE.resolve() in (destination, *destination.parents):
        parser.error("Choose a separate output directory; do not overwrite the committed evidence.")
    shards = PARQUETS[args.split]
    if args.parquet and len(args.parquet) != len(shards):
        parser.error(f"--split {args.split} requires {len(shards)} --parquet file(s) in shard order.")

    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    limit, panels = baseline_settings()
    rows = []
    for index, (filename, sha256) in enumerate(shards):
        path = args.parquet[index] if args.parquet else Path(
            hf_hub_download(
                repo_id=DATASET,
                repo_type="dataset",
                revision=REVISION,
                filename=filename,
                cache_dir=args.cache_dir,
                local_files_only=args.local_files_only,
            )
        )
        if file_sha256(path) != sha256:
            raise ValueError(f"Dataset file SHA-256 differs from the pinned evidence artifact: {filename}")
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(batch_size=512, columns=["pmid", "abstract", "fulltext_processed", "reactions"]):
            for row in batch.to_pylist():
                rows.append(check_article(row, len(rows), limit, panels))
    if len(rows) != EXPECTED_ROWS[args.split]:
        raise ValueError(f"Unexpected {args.split} row count: {len(rows)}.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "per_article.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "dataset": DATASET,
        "dataset_revision": REVISION,
        "truncation_limit_characters": limit,
        "llm_input": "fulltext_processed[:TRUNCATION_LIMIT]",
        "method": "bool(abstract.strip()) and abstract in fulltext_processed[:TRUNCATION_LIMIT]",
        "reaction_panels": panels,
        "per_article_csv_sha256": file_sha256(csv_path),
        "first_250": summarize(rows[:250], limit),
        f"all_{args.split}": summarize(rows, limit),
        "panels_first_250": {
            name: summarize([row for row in rows[:250] if row[f"{name}_positive"]], limit) for name in panels
        },
    }
    if args.split == "test":
        summary.update(filename=shards[0][0], parquet_sha256=shards[0][1])
    else:
        summary["parquet_files"] = [{"filename": name, "sha256": sha256} for name, sha256 in shards]
        summary["panels_all"] = {
            name: summarize([row for row in rows if row[f"{name}_positive"]], limit) for name in panels
        }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if args.check_reference:
        reference_name = "summary.json" if args.split == "test" else f"{args.split}_summary.json"
        expected = json.loads((REFERENCE / reference_name).read_text(encoding="utf-8"))
        if summary != expected:
            raise ValueError("Reproduced summary or per-article CSV hash differs from the committed evidence.")
        if args.split == "test":
            # Git may use CRLF on Windows; compare the original CSV with universal newlines.
            if csv_path.read_text(encoding="utf-8") != (REFERENCE / "per_article.csv").read_text(encoding="utf-8"):
                raise ValueError("Reproduced test CSV differs from the committed rows.")
        print(f"Reference comparison passed for {args.split}: summary and per-article CSV match.")
    return int(any(not row["exact_prefix"] for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
