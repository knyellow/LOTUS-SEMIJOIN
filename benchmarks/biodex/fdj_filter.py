"""A lexical candidate filter inspired by FDJ for the BioDEX liver panel."""

import math
import re
from functools import lru_cache

FILTER_ID = "fdj_lexical_liver_v1"

ALIASES = {
    "Drug-induced liver injury": (
        "DILI",
        "drug induced hepatotoxicity",
        "drug induced hepatic injury",
        "drug related liver injury",
    ),
    "Hepatic function abnormal": (
        "abnormal liver function",
        "hepatic dysfunction",
        "impaired liver function",
        "abnormal liver function tests",
    ),
    "Hepatotoxicity": ("liver toxicity", "hepatic toxicity", "hepatotoxic"),
    "Liver injury": ("hepatic injury", "liver damage", "hepatocellular injury"),
    "Hepatic failure": ("liver failure", "hepatic insufficiency", "liver insufficiency"),
    "Hepatic enzyme increased": (
        "elevated liver enzymes",
        "increased liver enzymes",
        "raised liver enzymes",
        "transaminitis",
        "elevated transaminases",
        "increased transaminases",
        "elevated aminotransferases",
        "aminotransferase elevation",
        "elevated ALT",
        "elevated AST",
    ),
    "Acute hepatic failure": ("acute liver failure", "fulminant hepatic failure", "fulminant liver failure"),
    "Hepatitis": ("hepatic inflammation", "liver inflammation"),
    "Immune-mediated hepatitis": (
        "immune related hepatitis",
        "immunotherapy related hepatitis",
        "immune checkpoint inhibitor hepatitis",
    ),
    "Hepatic necrosis": ("liver necrosis", "hepatocellular necrosis", "necrosis of the liver"),
}

WORDS = re.compile(r"[^\W_]+")
STOP_WORDS = {
    "a",
    "an",
    "and",
    "by",
    "due",
    "in",
    "of",
    "or",
    "the",
    "to",
    "with",
    "drug",
    "induced",
    "related",
    "mediated",
    "function",
    "tests",
}


@lru_cache(maxsize=None)
def _alias_features(reaction: str) -> tuple[tuple[str, frozenset[str]], ...]:
    features = []
    for alias in (reaction, *ALIASES.get(reaction, ())):
        tokens = WORDS.findall(alias.casefold())
        if tokens:
            phrase = " " + " ".join(tokens) + " "
            features.append((phrase, frozenset(tokens) - STOP_WORDS))
    return tuple(features)


def score_article(text: str, reactions: list[str]) -> list[float] | None:
    """Score aliases and partial token evidence in one normalized input prefix."""
    if not isinstance(text, str):
        return None
    tokens = WORDS.findall(text.casefold())
    if not tokens:
        return None
    normalized = " " + " ".join(tokens) + " "
    words = set(tokens)
    scores = []
    for reaction in reactions:
        score = 0.0
        for phrase, terms in _alias_features(reaction):
            if phrase in normalized:
                score = 1.0
                break
            if terms:
                score = max(score, 0.5 * len(words & terms) / len(terms))
        scores.append(score)
    return scores


def select_candidates(scores: list[float] | None, n_reactions: int, threshold: float) -> list[int]:
    """Keep candidates in their original order, including all on missing evidence."""
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("The filter threshold must be between 0 and 1.")
    if scores is None:
        return list(range(n_reactions))
    if len(scores) != n_reactions:
        raise ValueError("Expected one filter score per reaction label.")
    return [index for index, score in enumerate(scores) if score >= threshold]


def calibrate(rows: list[dict], target: float) -> dict:
    """Find the highest threshold retaining at least one gold match in the target fraction."""
    if not 0.0 < target <= 1.0:
        raise ValueError("The target retention must be greater than 0 and at most 1.")
    positive_scores = []
    for row in rows:
        gold = row["gold_matches"]
        if gold:
            scores = row["scores"]
            positive_scores.append(1.0 if scores is None else max(scores[index] for index in gold))
    if not positive_scores:
        raise ValueError("Calibration requires at least one gold-positive article.")
    positive_scores.sort(reverse=True)
    required = math.ceil(target * len(positive_scores))
    threshold = positive_scores[required - 1]
    retained = sum(score >= threshold for score in positive_scores)
    return {
        "threshold": threshold,
        "target_retention": target,
        "n_positive": len(positive_scores),
        "n_positive_retained": retained,
        "n_positive_pruned": len(positive_scores) - retained,
        "observed_positive_retention": retained / len(positive_scores),
    }
