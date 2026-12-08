"""Prepare and audit fixed Stack Overflow question splits from the SemJoin artifact."""

import argparse
import csv
import hashlib
import json
import re
from collections import defaultdict
from html.parser import HTMLParser
from pathlib import Path
from urllib.request import urlopen

REVISION = "d16b468846326baf2b325ffca735dd0d0f37bde3"
SOURCE = f"https://raw.githubusercontent.com/Kronk12/CS-541-Semantic-Join-Exploration/{REVISION}/data"
HASHES = {
    "stack_questions.csv": "115e51cc7235bd29b68dbc1e996e58a747a464affce332e0ba3e97e7adb82979",
    "stack_tags.csv": "5779866b417dc5ceff96bec97162d6978cb5e92de0529fe4886b6b5cf586a906",
    "table_a_stack.csv": "f0a63f41632b618cd91061cf0df41494bea4c0006ab6c4f891d4564e321bb841",
    "table_b_stack.csv": "5e1d7972177a9173de98b139481cd8bff51f8c9b83414bbfa0404a1e49f50546",
    "stack_ground_truth.csv": "17bb030acda5deba4df60abcea9f866991d50dd7d0aa12cbde80029aa1e463ec",
}
TAGS = ("python", "database", ".net", "linux", "multithreading", "c++", "sql-server", "c#", "java", "html")
SEED = "20261207"
MAX_CHARS = 8000
REVIEWED = {
    "19017350", "34157760", "4504820", "413700", "32434240", "2968270",
    "17559710", "7669450", "7294830", "37158500", "28746050", "20862900",
    "32156920", "2778470", "18924120", "16502270", "28696910", "13882970",
    "11962750", "26556880",
}
REFERENCE = Path(__file__).with_name("input_evidence.json")


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class VisibleHTML(HTMLParser):
    """Keep displayed prose and code, discarding markup, attributes and hidden text."""

    BLOCK = {"p", "br", "pre", "blockquote", "div", "li", "ul", "ol", "table", "tr", "td"}
    HIDDEN = {"script", "style"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.hidden = 0

    def handle_starttag(self, tag, attrs):
        if tag in self.HIDDEN:
            self.hidden += 1
        elif tag in self.BLOCK and not self.hidden:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self.HIDDEN and self.hidden:
            self.hidden -= 1
        elif tag in self.BLOCK and not self.hidden:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(data)


def question_text(title: str, html: str) -> str:
    parser = VisibleHTML()
    parser.feed(html)
    parser.close()
    body = re.sub(r"\n{3,}", "\n\n", "".join(parser.parts)).strip()
    return title.strip() + "\n\n" + body


def source_rows(source_dir: Path, name: str, download: bool) -> list[dict]:
    path = source_dir / name
    if download and not path.exists():
        with urlopen(f"{SOURCE}/{name}", timeout=60) as response:
            data = response.read()
        if sha(data) != HASHES[name]:
            raise ValueError(f"Unexpected download hash: {name}")
        with path.open("xb") as output:
            output.write(data)
    if sha(path.read_bytes()) != HASHES[name]:
        raise ValueError(f"Unexpected source file hash: {name}")
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def prepare(source_dir: Path, download: bool) -> tuple[dict, dict, list]:
    raw, tagged, released, targets, gold_pairs = [
        source_rows(source_dir, name, download) for name in HASHES
    ]
    targets = {row["concept_id"]: row["concept_name"] for row in targets}
    if tuple(targets.values()) != TAGS:
        raise ValueError("Unexpected Stack Overflow target tags or order.")
    questions = {row["Id"]: question_text(row["Title"], row["Body"]) for row in raw}
    if len(questions) != len(raw):
        raise ValueError("Question IDs must be unique.")
    labels = defaultdict(set)
    for row in tagged:
        labels[row["Id"]].add(row["Tag"])
    if not questions.keys() <= labels.keys():
        raise ValueError("Some questions have no source tag metadata.")
    released_ids = {row["question_id"] for row in released}
    expected_pairs = {(row["question_id"], targets[row["concept_id"]]) for row in gold_pairs}
    if expected_pairs != {(qid, tag) for qid in released_ids for tag in labels[qid].intersection(TAGS)}:
        raise ValueError("Source tags disagree with the released benchmark pairs.")

    keys = {qid: sha(" ".join(text.split()).casefold().encode()) for qid, text in questions.items()}
    exposed = {keys[qid] for qid in released_ids | REVIEWED}
    groups = defaultdict(list)
    for qid, key in keys.items():
        if key not in exposed:
            groups[key].append(qid)
    ordered = sorted((min(ids, key=int) for ids in groups.values()), key=lambda qid: sha(f"{SEED}:{qid}".encode()))
    splits = {"validation": ordered[:500], "test": ordered[500:750]}
    if tuple(map(len, splits.values())) != (500, 250):
        raise ValueError("Incomplete calibration or test split.")

    # Both models consume exactly this bounded question. Gold stays in separate fields.
    data = {split: [
        {"question_id": qid, "text": questions[qid][:MAX_CHARS], "gold_tags": [tag for tag in TAGS if tag in labels[qid]]}
        for qid in ids
    ] for split, ids in splits.items()}
    audit_rows = [
        {"split": split, "_qid": index, "question_id": qid,
         "title_and_body_chars": len(questions[qid]), "llm_chars": len(data[split][index]["text"]),
         "full_question_present": len(questions[qid]) <= MAX_CHARS,
         "proxy_equals_llm_input": True}
        for split, ids in splits.items() for index, qid in enumerate(ids)
    ]

    def counts(ids):
        lengths = [len(questions[qid]) for qid in ids]
        positives = sum(bool(labels[qid].intersection(TAGS)) for qid in ids)
        return {
            "questions": len(ids), "positive": positives, "negative": len(ids) - positives,
            "by_tag": {tag: sum(tag in labels[qid] for qid in ids) for tag in TAGS},
            "max_chars": max(lengths), "over_8000": sum(n > MAX_CHARS for n in lengths),
            "full_question_present": sum(n <= MAX_CHARS for n in lengths),
        }

    evidence = {
        "source_revision": REVISION, "source_sha256": HASHES, "seed": SEED, "tags": list(TAGS),
        "source": counts(questions), "released": counts(released_ids), "released_gold_pairs": len(expected_pairs),
        "test_validation_id_overlap": len(set(splits["test"]) & set(splits["validation"])),
        "test_validation_text_overlap": len({keys[q] for q in splits["test"]} & {keys[q] for q in splits["validation"]}),
        "splits": {name: counts(ids) for name, ids in splits.items()},
    }
    return data, evidence, audit_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--check-reference", action="store_true")
    args = parser.parse_args()
    if args.download:
        args.source_dir.mkdir(parents=True, exist_ok=True)
    data, evidence, audit_rows = prepare(args.source_dir, args.download)
    args.output_dir.mkdir(parents=True)
    input_path = args.output_dir / "input.json"
    input_path.write_text(json.dumps(data, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    evidence["input_sha256"] = sha(input_path.read_bytes())
    csv_path = args.output_dir / "per_question.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(audit_rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(audit_rows)
    evidence["per_question_sha256"] = sha(csv_path.read_bytes())
    if args.check_reference and evidence != json.loads(REFERENCE.read_text(encoding="utf-8")):
        raise ValueError("Prepared input or per-question audit differs from the reference.")
    summary = json.dumps(evidence, indent=2, ensure_ascii=False) + "\n"
    (args.output_dir / "summary.json").write_text(summary, encoding="utf-8", newline="\n")
    print(summary, end="")


if __name__ == "__main__":
    main()
