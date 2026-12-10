"""Verify the public historical diagnostic projections. Uses only the standard library."""
import argparse
import csv
import hashlib
import io
import json
import re
import zipfile
from collections import Counter
from datetime import datetime
from pathlib import Path


def check(condition, message):
    if not condition:
        raise ValueError(message)


def csv_rows(archive, name):
    return list(csv.DictReader(io.StringIO(archive.read(name).decode("utf-8"))))


def verify_diagnostics(folder):
    folder = Path(folder)
    report = json.loads((folder / "details" / "diagnostics.json").read_bytes())
    trace_path = folder / "details" / "diagnostic_traces.zip"
    check(hashlib.sha256(trace_path.read_bytes()).hexdigest() == report["diagnostic_traces_zip_sha256"],
          "Trace archive checksum mismatch")
    with zipfile.ZipFile(trace_path) as traces:
        for number, record in report["live_runs"].items():
            prefix = record["trace_prefix"]
            warning_sums = [0, 0]
            previous = 0
            for row in csv_rows(traces, prefix + "_warning_scan.csv"):
                first, last = int(row["first_line"]), int(row["last_line"])
                check(first == previous + 1 and last >= first, "Client scan has a gap or overlap")
                for i, field in enumerate(("defaulting_to_true_per_line", "output_token_limit_per_line")):
                    counts = int(row[field])
                    check(counts >= 0, "Negative warning count")
                    warning_sums[i] += (last - first + 1) * counts
                previous = last
            check(previous == record["lines"] and warning_sums == [
                record["defaulting_to_true"], record["output_token_limit"]], "Client warning totals differ")
            progress = csv_rows(traces, prefix + "_progress.csv")
            excerpt = traces.read(record["verbatim_excerpt"]).decode("utf-8").splitlines()
            check(excerpt[0] == "source_line\tverbatim_utf8_line", "Unknown client excerpt header")
            verbatim = {int(n): line for n, line in (s.split("\t", 1) for s in excerpt[1:])}
            check(len(verbatim) == len(excerpt) - 1 == record["verbatim_source_lines"], "Excerpt line count differs")
            for r in progress:
                line = verbatim[int(r["line"])]
                pattern = r"join_full chunk \d+-\d+: (\d+) calls, [\d.]+s" if number == "1" else r"early_stop \d+/\d+: qid=\d+ calls=(\d+) matched=.+"
                match = re.fullmatch(pattern, line)
                check(match and int(match[1]) == int(r["logical_pair_evaluations"]), "Excerpt and progress record differ")
            calls = sum(int(r["logical_pair_evaluations"]) for r in progress)
            check(len(progress) == record["progress_records"] and calls == record["logical_pair_evaluations"],
                  "Client progress totals differ")
            if number == "1":
                documents = [i for r in progress for i in range(int(r["first_document_index"]), int(r["last_document_index"]) + 1)]
                check(documents == list(range(250)), "Full join progress is incomplete")
            else:
                check([int(r["ordinal"]) for r in progress] == list(range(1, len(progress) + 1)) and
                      all(int(r["document_total"]) == len(progress) for r in progress), "Early stop progress is incomplete")
            summary = json.loads((folder / f"summary_{number}.json").read_bytes())
            if number in {"1", "2"}:
                summary, = summary["runs"].values()
            else:
                check(summary["resumed"] == record["resume"]["resumed"], "Resume status differs from summary")
            check(summary["lm_calls"] == calls, "Logged logical evaluations differ from original summary")
        for key, record in report["server_logs"].items():
            events = csv_rows(traces, record["trace"])
            lines = [int(r["line"]) for r in events]
            check(lines == sorted(set(lines)) and all(1 <= n <= record["lines"] for n in lines), "Invalid server line numbers")
            check(len(events) == record["release_events"] and sum(int(r["truncated"]) != 0 for r in events)
                  == record["truncated_nonzero"], "Server release totals differ")
            if key in report["live_runs"]:
                check(len(events) == report["live_runs"][key]["logical_pair_evaluations"],
                      "Dedicated server and client totals differ")
            elif events:
                windows = {n: tuple(datetime.fromisoformat(x.replace("Z", "+00:00")) for x in bounds)
                           for n, bounds in report["completion"]["launcher_windows_utc"].items()}
                counts = Counter()
                for event in events:
                    when = datetime.fromisoformat(event["estimated_utc"].replace("Z", "+00:00"))
                    window = next((n for n, (a, b) in windows.items() if a <= when < b), "outside")
                    check(window == event["launcher_window"], "Event placed in an incorrect launcher window")
                    counts[window] += 1
                check(dict(counts) == record["releases_by_launcher_window"], "Shared server window counts differ")
        if "server_reconciliation" in report:
            recap = report["server_reconciliation"]
            calls = sum(r["logical_pair_evaluations"] for r in report["live_runs"].values())
            check(calls == recap["logical_pair_evaluations"] and calls + recap["collection_report_preflights_for_proxy_suite"]
                  + recap["collection_report_preflights_for_baselines"] == report["server_logs"]["shared_run_server"]["release_events"],
                  "Shared server and preflight reconciliation differs")
    # Existing public evidence contains the CPU and V100 score and timer records.
    with zipfile.ZipFile(folder / "evidence.zip") as evidence:
        by_hash = {hashlib.sha256(raw).hexdigest(): raw for name in evidence.namelist() for raw in [evidence.read(name)]}
    def public_bytes(source):
        digest = report["sources"][source]["sha256"]
        check(digest in by_hash, f"Matching source bytes missing from original evidence archive: {source}")
        return by_hash[digest]
    for stage in report["score_checks"]:
        if stage["stage"].endswith("_rtx4060"):
            continue
        cpu, gpu = (json.loads(public_bytes(stage[k])) for k in ["cpu_scores", "aux_scores"])
        check(all(cpu[k] == gpu[k] for k in ("scorer", "split", "chunks_sha256", "reactions", "input_sha256")),
              "Score input or scorer differs")
        check(cpu["input_sha256"] == stage["input_sha256"] and cpu["chunks_sha256"] == stage["chunks_sha256"],
              "Score fingerprint differs from diagnostic summary")
        check(len(cpu["articles"]) == len(gpu["articles"]) == stage["documents"], "Score document counts differ")
        for a, b in zip(cpu["articles"], gpu["articles"]):
            check(all(a[k] == b[k] for k in ["_qid", "gold_matches", "n_chunks"]), "Document alignment differs")
        for side, obj in [("cpu", cpu), ("aux", gpu)]:
            check(float(public_bytes(stage[side + "_external_timer"])) == stage[side + "_external_s"], "Wall timer differs")
            check(obj["embedding_time_s"] == stage[side + "_internal_s"] and obj["embedding_device"] == stage[side + "_device"],
                  "Score device or internal timer differs")
            counts = stage[side + "_score_log"]
            scores = [r["scores"] for r in obj["articles"]]
            check(sum(map(len, scores)) == counts["values"] and sum(r.count(None) for r in scores) == counts["null_scores"]
                  and sum(None in r for r in scores) == counts["affected_articles"], "Null-score totals differ")
    return report["panel"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel_directory", type=Path)
    args = parser.parse_args()
    panel = verify_diagnostics(args.panel_directory)
    print(f"Verified {panel} client and server traces and CPU/V100 score evidence.")
