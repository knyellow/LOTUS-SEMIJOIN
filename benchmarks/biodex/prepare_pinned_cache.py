"""Optional cold-start setup for the benchmark's dedicated Hugging Face cache."""

import argparse
import os
from pathlib import Path

PINNED_MODELS = {
    "e5": ("intfloat/e5-base-v2", "f52bf8ec8c7124536f0efb74aca902b2995e5bcd"),
    "biolord": ("FremyCompany/BioLORD-2023", "167aab527b238a50ca65224e6319215d2ff4fc9f"),
}
MODEL_REVISIONS = {name: revision for name, (_, revision) in PINNED_MODELS.items()}


def prepare_model(name: str, revision: str, hub: Path) -> None:
    from sentence_transformers import SentenceTransformer

    ref = hub / f"models--{name.replace('/', '--')}" / "refs" / "main"

    def check_ref() -> None:
        if ref.read_text(encoding="ascii") != revision:
            raise ValueError(f"{ref} points to another revision. Use a new dedicated cache.")

    if ref.exists():
        check_ref()
    model = SentenceTransformer(name, device="cpu", revision=revision, cache_folder=str(hub))
    if model[0].auto_model.config._commit_hash != revision:
        raise ValueError(f"Cache preparation did not load {name} at {revision}.")
    # Live benchmark loads use the default offline alias. Never replace an existing ref.
    ref.parent.mkdir(parents=True, exist_ok=True)
    try:
        with ref.open("x", encoding="ascii") as stream:
            stream.write(revision)
    except FileExistsError:
        check_ref()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("blood", "stack"), required=True)
    args = parser.parse_args()

    from huggingface_hub.constants import HF_HUB_CACHE

    root = Path(os.environ["HF_HOME"]).resolve()
    hub = root / "hub"
    if Path(HF_HUB_CACHE).resolve() != hub or Path(os.environ["SENTENCE_TRANSFORMERS_HOME"]).resolve() != hub:
        raise ValueError("Set both HF_HUB_CACHE and SENTENCE_TRANSFORMERS_HOME to the dedicated HF_HOME/hub.")
    for name in ("TRANSFORMERS_CACHE", "PYTORCH_TRANSFORMERS_CACHE", "PYTORCH_PRETRAINED_BERT_CACHE"):
        if name in os.environ:
            raise ValueError(f"Unset {name} before preparing and running the benchmark.")

    if args.profile == "blood":
        from datasets import config, load_dataset

        from audit_abstract_containment import DATASET, REVISION

        if Path(config.HF_DATASETS_CACHE).resolve() != root / "datasets":
            raise ValueError("Set HF_DATASETS_CACHE to the dedicated HF_HOME/datasets.")
        for split in ("test", "validation"):
            print(split, len(load_dataset(DATASET, revision=REVISION, split=split)), flush=True)
    for name in PINNED_MODELS if args.profile == "blood" else ("e5",):
        model, revision = PINNED_MODELS[name]
        prepare_model(model, revision, hub)
        print(model, revision, flush=True)


if __name__ == "__main__":
    main()
