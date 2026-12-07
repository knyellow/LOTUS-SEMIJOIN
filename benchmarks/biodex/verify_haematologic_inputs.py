"""Check the blood-panel suite against the input fingerprints from the liver run."""

import json
import sys
from importlib.metadata import version
from pathlib import Path

if __package__:
    from .semijoin_baseline import HAEMATOLOGIC_REACTIONS, TRUNCATION_LIMIT, load_articles
    from .semijoin_pruning import MODELS, article_digest, digest, tokenizer_digest
else:
    from semijoin_baseline import HAEMATOLOGIC_REACTIONS, TRUNCATION_LIMIT, load_articles
    from semijoin_pruning import MODELS, article_digest, digest, tokenizer_digest

# (article count, panel positives, input SHA-256, abstract chunks SHA-256)
SPLITS = {
    "test": (
        250, 32,
        "99d513bb00a15beae699300cd3b010c10de521f6339a9ed7f4af22f19ce8ce47",
        "90aa22708f9a3ac0ec5c620265c3ef38df187cca22eaa161da1684eb04df3d87",
    ),
    "validation": (
        2886, 343,
        "18055c2fb311a5a5fd06343dfc4a3865cfea245862448bc3470e964406d3be95",
        "044a4605a6e7f18611fa47b2805488ae22bce7743175924c663cc2ba7b33eeea",
    ),
}
GOLD_MATCHES_SHA256 = {
    "test": "56e797510c183d6922f2c6ed7c253418de66bddfe45c9d100bd9f8c7af4e336e",
    "validation": "b16972d3f25ceda736c0abe737aef280b21003fe0f4ff38e68309c9d8453d3c8",
}
MODEL_REVISIONS = {
    "e5": "f52bf8ec8c7124536f0efb74aca902b2995e5bcd",
    "biolord": "167aab527b238a50ca65224e6319215d2ff4fc9f",
}
TOKENIZER_HASHES = {
    "e5": "bf2934a945959f568c972034f8b148a77f5b2e471a4596dea0a7dc503ee09436",
    "biolord": "67e0897e97d15262f93759815652c4cbfdfbee2abefcc4731734f34261785833",
}
PACKAGE_VERSIONS = {
    "datasets": "5.0.1",
    "huggingface-hub": "0.36.0",
    "litellm": "1.80.0",
    "numpy": "1.26.4",
    "pandas": "2.3.3",
    "pyarrow": "21.0.0",
    "sentence-transformers": "3.4.1",
    "tokenizers": "0.22.1",
    "transformers": "4.57.1",
}


def verify_scores(scores: dict, model: str, split: str) -> None:
    count, positives, input_hash, chunks_hash = SPLITS[split]
    rows, scorer = scores["articles"], scores["scorer"]
    tokenizers = scorer["chunking"]["tokenizers"]
    if (
        scores["reactions"] != HAEMATOLOGIC_REACTIONS
        or scores["embedding_device"] != "cpu"
        or len(rows) != count
        or sum(bool(row["gold_matches"]) for row in rows) != positives
        or digest([row["gold_matches"] for row in rows]) != GOLD_MATCHES_SHA256[split]
        or scores["input_sha256"] != input_hash
        or scores["chunks_sha256"] != chunks_hash
        or scorer["revision"] != MODEL_REVISIONS[model]
        or {name: info["sha256"] for name, info in tokenizers.items()} != TOKENIZER_HASHES
    ):
        raise ValueError(f"Unexpected blood-panel input, scorer or device for {model} {split}.")


def verify_environment() -> None:
    import lotus
    import torch

    if Path(lotus.__file__).resolve().parent != Path(__file__).resolve().parents[2] / "lotus":
        raise ValueError("Install LOTUS from this checkout with python -m pip install --no-deps -e .")
    if sys.version_info[:3] != (3, 11, 18) or torch.__version__ != "2.9.1+cu128":
        raise ValueError(
            f"Expected Python 3.11.18 and torch 2.9.1+cu128, found {sys.version.split()[0]} and {torch.__version__}."
        )
    for package, expected in PACKAGE_VERSIONS.items():
        actual = version(package)
        if actual != expected:
            raise ValueError(f"Expected {package}=={expected}, found {actual}.")


def main() -> None:
    from lotus.models import SentenceTransformersRM

    verify_environment()
    if TRUNCATION_LIMIT != 8000:
        raise ValueError("The LLM input limit differs from the liver experiment.")
    for split, (count, positives, input_hash, _) in SPLITS.items():
        articles = load_articles(250 if split == "test" else None, split=split, include_abstract=True)
        n_positive = sum(
            bool(set(labels).intersection(HAEMATOLOGIC_REACTIONS)) for labels in articles["reactions_list"]
        )
        actual = (len(articles), n_positive, article_digest(articles))
        if actual != (count, positives, input_hash):
            raise ValueError(f"{split} differs from the expected input: {actual}")
        print(json.dumps({"split": split, "n_articles": count, "n_positive": positives, "input_sha256": input_hash}))
    for name, model in MODELS.items():
        rm = SentenceTransformersRM(model=model, device="cpu", normalize_embeddings=True)
        revision = rm.transformer[0].auto_model.config._commit_hash
        tokenizer_hash = tokenizer_digest(rm.transformer.tokenizer)
        if revision != MODEL_REVISIONS[name] or tokenizer_hash != TOKENIZER_HASHES[name]:
            raise ValueError(f"Cached {model} revision or tokenizer differs from the liver experiment.")
        print(json.dumps({"model": model, "revision": revision, "tokenizer_sha256": tokenizer_hash}))
        del rm


if __name__ == "__main__":
    main()
