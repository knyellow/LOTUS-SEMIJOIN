"""Recheck the liver RTX 4060 score-only measurements against published CPU scores."""
import hashlib
import json
import math
from pathlib import Path
from zipfile import ZipFile


def check(condition, message):
    if not condition:
        raise ValueError(message)


def ordered_indices(scores):
    return sorted(range(len(scores)), key=scores.__getitem__, reverse=True)


def main():
    directory = Path(__file__).resolve().parent
    sources = json.loads((directory / "rtx4060_sources.json").read_text(encoding="utf8"))
    timing = {s["case"]: s for s in json.loads((directory.parent / "rtx4060_timings.json").read_text(encoding="utf8"))}
    with ZipFile(directory / "rtx4060_scores.zip") as rtx, ZipFile(directory.parent / "evidence.zip") as server:
        check(sorted(rtx.namelist()) == sorted(sources), "RTX source inventory")
        for name, source in sources.items():
            data = rtx.read(name)
            check(len(data) == source["bytes"] and hashlib.sha256(data).hexdigest() == source["sha256"], name)
        original = json.loads(rtx.read("comparison_with_server.json"))
        gpu_scores = {}
        for label, member in (("e5_test", "test/3.json"), ("biolord_test", "test/4.json"), ("biolord_validation", "validation.json")):
            cpu = json.loads(server.read(member))
            gpu = json.loads(rtx.read(label + ".json"))
            gpu_scores[label] = gpu
            for key in ("input_sha256", "chunks_sha256", "scorer", "reactions", "split"):
                check(cpu[key] == gpu[key], label + " " + key)
            t = timing[label]
            check(cpu["embedding_device"] == "cpu" and t["device"] == gpu["embedding_device"] == "cuda", label + " device")
            check(t["model_revision"] == gpu["scorer"]["revision"] and
                  all(t[k] == gpu[k] for k in ("input_sha256", "chunks_sha256")), label + " timing provenance")
            check(round(gpu["embedding_time_s"], 3) == t["embedding_time_s"], label + " internal timer")
            check(len(cpu["articles"]) == len(gpu["articles"]), label + " row count")
            changed = 0
            max_delta = 0
            for left, right in zip(cpu["articles"], gpu["articles"]):
                check(all(left[k] == right[k] for k in ("_qid", "n_chunks", "gold_matches")), label + " article")
                a, b = left["scores"], right["scores"]
                check(len(a) == len(b) == len(cpu["reactions"]), label + " label count")
                check(all(isinstance(x, (int, float)) and math.isfinite(x) for x in a+b), label + " invalid score")
                changed += ordered_indices(a) != ordered_indices(b)
                max_delta = max(max_delta, max(abs(x-y) for x,y in zip(a,b)))
            check(changed == original[label]["differently_ordered_documents"], label + " ordering")
            check(max_delta == original[label]["max_absolute_score_diff"], label + " cosine differences")
            print(f"{label}: {len(gpu['articles'])} documents, {changed} changed orders, max delta {max_delta:.9g}")
        report = json.loads((directory / "report_data.json").read_text(encoding="utf8"))
        rtx_gate = next(r["run"]["gate_audit"] for r in report["runs"] if r["report_date"] == "2026-12-07")
        skipped_by_policy = {}
        for key, validation, test in (
            ("old", json.loads(server.read("validation.json")), json.loads(server.read("test/5.json"))),
            ("new", gpu_scores["biolord_validation"], gpu_scores["biolord_test"]),
        ):
            positives = sorted(max(r["scores"]) for r in validation["articles"] if r["gold_matches"])
            device = "cpu" if key == "old" else "gpu"
            for policy, retention in (("conservative", 1.0), ("retain_95", 0.95)):
                cutoff = positives[len(positives) - math.ceil(retention * len(positives))]
                skipped = [r["_qid"] for r in test["articles"] if max(r["scores"]) < cutoff]
                check(cutoff == rtx_gate[policy][device + "_threshold"], key + " " + policy + " threshold")
                check(len(skipped) == rtx_gate[policy][device + "_pruned_n"], key + " " + policy + " skipped count")
                skipped_by_policy[key, policy] = set(skipped)
                if policy == "conservative":
                    check(skipped == original[policy][key + "_pruned"], key + " pruned documents")
                print(f"{device} {policy}: cutoff {cutoff:.9f}, skipped {len(skipped)}")
        for policy, audit in rtx_gate.items():
            changed = skipped_by_policy["old", policy] ^ skipped_by_policy["new", policy]
            check(len(changed) == audit["pruned_id_symmetric_diff_n"], policy + " changed IDs")


if __name__ == "__main__":
    main()
