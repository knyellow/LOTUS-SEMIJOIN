"""Check the published December results offline with Python's standard library."""

import argparse
import csv
import hashlib
import io
import json
import math
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

from verify_diagnostics import verify_diagnostics
from verify_metrics import report as render_metrics

ROOT = Path(__file__).resolve().parent


def check(actual, expected, context):
    if actual != expected:
        raise ValueError(f"{context}: expected {expected!r}, found {actual!r}")


def csv_rows(data):
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))


def check_files(directory, archive, sources):
    """Each loose payload and ZIP member must have one matching manifest row."""
    reports = {"evidence.zip", "README.ko.md", "results.csv", "sources.csv"}
    paths = {p.name for p in directory.iterdir() if p.is_file() and p.name not in reports}
    members = archive.namelist()
    check(len(set(members)), len(members), "duplicate ZIP members")
    paths.update("evidence.zip!" + name for name in members)
    check(sorted(row["path"] for row in sources), sorted(paths), directory.name + " manifest")
    for row in sources:
        path = row["path"]
        data = archive.read(path.split("!", 1)[1]) if "!" in path else (directory / path).read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        check(len(data), int(row["bytes"]), path + " bytes")
        check(digest, row["sha256"], path)
        if row["kind"] == "original":
            check(digest, row["source_sha256"], path + " original")


def quality(gold, ranked):
    selected = set(ranked)
    tp = len(selected & gold.keys())
    fp, fn = len(selected) - tp, len(gold) - tp
    result = dict(tp=tp, fp=fp, fn=fn, precision=tp / len(selected), recall=tp / len(gold),
                  f1=2 * tp / (len(selected) + len(gold)))
    for k in (5, 10, 20):
        counts = [(len(labels.intersection(ranked.get(qid, [])[:k])), len(labels)) for qid, labels in gold.items()]
        result[f"rp{k}"] = math.fsum(hits / min(k, total) for hits, total in counts) / len(gold)
        result[f"p{k}"] = sum(hits for hits, _ in counts) / (k * len(gold))
        result[f"r{k}"] = math.fsum(hits / total for hits, total in counts) / len(gold)
        result[f"f{k}"] = math.fsum(2 * hits / (k + total) for hits, total in counts) / len(gold)
    return result


def check_panel(panel, archive, rows):
    def read(name):
        return json.loads(archive.read(name))

    def seconds(name):
        return float(archive.read("time/" + name + ".txt"))

    directory = ROOT / panel
    base = 3 if panel == "stackoverflow" else 4
    experiments = [1, 2, 3, 5] if base == 3 else [1, 2, 3, 4, 5]
    keys = [(n, "live", "conservative" if n == 5 else "") for n in experiments]
    keys.extend((5, "replay", policy) for policy in ("conservative", "retain_95"))
    check(sorted((int(r["experiment"]), r["mode"], r["policy"]) for r in rows), sorted(keys), panel)

    reference = read(f"test/{base}.json")
    labels = reference["reactions"]
    cohort = {article["_qid"] for article in reference["articles"]}
    gold = {a["_qid"]: {labels[i] for i in a["gold_matches"]} for a in reference["articles"] if a["gold_matches"]}
    full = {int(pair["_qid"]) for pair in csv_rows(archive.read("live/1/pairs.csv"))}
    validation = read("validation.json")
    policies = json.loads((directory / "thresholds.json").read_bytes())["policies"]
    positives = [a for a in validation["articles"] if a["gold_matches"]]
    maxima = sorted(max(a["scores"]) for a in positives if None not in a["scores"])
    for policy, retention in (("conservative", 1.0), ("retain_95", 0.95)):
        allowed = len(positives) - math.ceil(retention * len(positives))
        check(policies[policy]["threshold"], maxima[min(allowed, len(maxima) - 1)], f"{panel} {policy} cutoff")

    for row in rows:
        n, mode, policy = int(row["experiment"]), row["mode"], row["policy"]
        context = f"{panel}/{n}/{mode}/{policy}"
        if n <= 2:
            ranked = defaultdict(list)
            for pair in csv_rows(archive.read(f"live/{n}/pairs.csv")):
                ranked[int(pair["_qid"])].append(pair["reaction"])
            for names in ranked.values():
                names.sort(key=labels.index)
            first = [labels.index(value[0]) + 1 for value in ranked.values()]
            gold_first = [min(labels.index(name) for name in names) + 1 for names in gold.values()]
            calls = len(cohort) * len(labels)
            if n == 2:
                records = [json.loads(line) for line in archive.read("live/2/early_stop_progress.jsonl").splitlines()]
                calls = sum(a["lm_calls"] for a in records)
                check({a["_qid"]: [a["matched"]] for a in records if a["matched"] is not None},
                      dict(ranked), context + " progress")
            summary = json.loads((directory / f"summary_{n}.json").read_bytes())
            summary = summary["runs"]["join_full" if n == 1 else "early_stop"]
            pruned = set()
        else:
            if mode == "replay":
                replay = read(f"replay/{policy}.json")
                records, summary = replay["articles"], replay["summary"]
                check(replay["source_manifest"]["experiment"], base, context + " replay source")
                decisions = {a["_qid"]: (a["matched"], a["lm_calls"]) for a in read(f"live/{base}/articles.json")}
                for article in records:
                    original = (None, 0) if article["pruned"] else decisions[article["_qid"]]
                    check((article["matched"], article["lm_calls"]), original, context + " saved decision")
            else:
                records = read(f"live/{n}/articles.json")
                summary = json.loads((directory / f"summary_{n}.json").read_bytes())
            check(sorted(a["_qid"] for a in records), sorted(cohort), context + " document IDs")
            ranked = {a["_qid"]: [a["matched"]] for a in records if a["matched"] is not None}
            calls = sum(a["lm_calls"] for a in records)
            first = [a["lm_calls"] for a in records if a["matched"] is not None]
            gold_first = [a["first_gold_witness_rank"] for a in records if a["_qid"] in gold]
            pruned = {a["_qid"] for a in records if a["pruned"]}
            if n == 5:
                cutoff = policies[policy]["threshold"]
                scores = read(f"test/{base if mode == 'replay' else 5}.json")["articles"]
                check(pruned, {a["_qid"] for a in scores if None not in a["scores"] and max(a["scores"]) < cutoff},
                      context + " pruned documents")

        check(calls, summary["lm_calls"], context + " summary calls")
        expected = quality(gold, ranked)
        shared = len(ranked.keys() & full)
        expected.update(calls=calls, n_selected=len(ranked),
                        vs_full_precision=shared / len(ranked), vs_full_recall=shared / len(full),
                        vs_full_f1=2 * shared / (len(ranked) + len(full)),
                        first_true_mean=sum(first) / len(first), first_gold_mean=sum(gold_first) / len(gold_first))
        expected.update(pruned=len(pruned), pruned_gold=len(pruned & gold.keys()))
        if mode == "live":
            whole = seconds(f"live_{n}")
            test = whole - seconds("validation") - seconds("calibrate") if n == 5 else whole
            v100 = test
            if n >= 3:
                gpu_case = 4 if panel == "liver" and n == 5 else n
                v100 = test - seconds(f"cpu_test_{n}") + seconds(f"v100_test_{gpu_case}")
            expected.update(wall_s=whole, test_cpu_s=test, test_v100_s=v100)
        else:
            for key in ("wall_s", "test_cpu_s", "test_v100_s"):
                check(row[key], "", context + " " + key)
        for key, value in expected.items():
            if key in ("calls", "tp", "fp", "fn", "n_selected", "pruned", "pruned_gold"):
                check(int(row[key]), value, context + " " + key)
            else:
                places = 2 if key.endswith(("_s", "_mean")) else 4
                check(float(row[key]), round(value, places), context + " " + key)


if __name__ == "__main__":
    panels = sorted(p.name for p in ROOT.iterdir() if (p / "results.csv").is_file())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=panels, help="Benchmark results to verify")
    panel = parser.parse_args().panel
    directory = ROOT / panel
    rows = csv_rows((directory / "results.csv").read_bytes())
    sources = csv_rows((directory / "sources.csv").read_bytes())
    for table in (rows, sources):
        check({row["panel"] for row in table}, {panel}, "panel")
    with ZipFile(directory / "evidence.zip") as archive:
        check_files(directory, archive, sources)
        check_panel(panel, archive, rows)
        detailed = render_metrics(panel, directory, archive)
        check((directory / "details" / "metrics.ko.md").read_text(encoding="utf8"), detailed, "detailed metrics")
    check(verify_diagnostics(directory), panel, "diagnostic traces")
    print(f"{panel}: verified {len(rows)} result rows and {len(sources)} source hashes")
