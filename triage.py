"""Run the two Hugging Face classifiers and combine their results."""

import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

MAX_EMAIL_CHARS = 24_000
MAX_SUBJECT_CHARS = 1_000
MAX_URL_CHARS = 2_048
MAX_URLS = 20
URL_PATTERN = re.compile(r"(?:https?://|www\.)[^\s<>\"'。，、；！？（）「」『』【】]+", re.IGNORECASE)


@dataclass(frozen=True)
class Candidate:
    repo: str
    revision: str
    negative: str
    positive: str
    max_length: int


@dataclass(frozen=True)
class Assessment:
    state: str
    score: float | None = None


def candidates(task: str) -> list[Candidate]:
    config = Path(__file__).with_name("models.json")
    return [Candidate(**row) for row in json.loads(config.read_text(encoding="utf-8"))[task]]


def load_classifier(candidate: Candidate, device: int, local_path: Path | None = None):
    os.environ.setdefault("HF_HOME", str(Path(__file__).parent.resolve() / "models" / "hf-cache"))
    from transformers import pipeline

    classifier = pipeline(
        "text-classification",
        model=str(local_path) if local_path else candidate.repo,
        revision=None if local_path else candidate.revision,
        device=device,
        trust_remote_code=False,
        model_kwargs={"use_safetensors": True},
    )
    labels = set(classifier.model.config.id2label.values())
    if not {candidate.positive, candidate.negative} <= labels:
        raise ValueError(f"Unexpected model labels: {sorted(labels)}")
    return classifier


def positive_scores(classifier, candidate: Candidate, texts: list[str], batch_size: int = 1):
    if not texts:
        return []
    max_length = min(candidate.max_length, classifier.tokenizer.model_max_length)
    max_length = min(max_length, classifier.model.config.max_position_embeddings)
    predictions = classifier(
        texts, top_k=None, truncation=True, max_length=max_length, batch_size=batch_size
    )
    if len(predictions) != len(texts):
        raise ValueError("Model output count does not match input count")
    scores = []
    for prediction in predictions:
        by_label = {row["label"]: float(row["score"]) for row in prediction}
        positive, negative = by_label[candidate.positive], by_label[candidate.negative]
        if not all(math.isfinite(x) and 0 <= x <= 1 for x in (positive, negative)):
            raise ValueError("Invalid model score")
        if positive + negative == 0:
            raise ValueError("Both applicable model scores are zero")
        scores.append(positive / (positive + negative))
    return scores


def as_url(value: str) -> str:
    """Validate a URL string without resolving or requesting it."""
    value = value.strip()
    if not value or len(value) > MAX_URL_CHARS or any(c.isspace() or ord(c) < 32 for c in value):
        raise ValueError("Invalid URL length or whitespace")
    parsed = urlsplit(value if "://" in value else f"https://{value}")
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
        raise ValueError("Expected an HTTP or HTTPS URL")
    if "." not in parsed.hostname and ":" not in parsed.hostname:
        raise ValueError("Expected a fully qualified hostname or IP address")
    _ = parsed.port  # Validate port syntax and range.
    return value


def extract_urls(text: str) -> tuple[list[str], bool]:
    urls = {}
    for match in URL_PATTERN.finditer(text):
        url = match.group().rstrip(".,;!?")
        for opening, closing in (("(", ")"), ("[", "]"), ("{", "}")):
            while url.endswith(closing) and url.count(closing) > url.count(opening):
                url = url[:-1]
        urls[url] = None
    return list(urls)[:MAX_URLS], len(urls) > MAX_URLS


def assess(score: float, review: float = 0.5, high: float = 0.8) -> Assessment:
    if score >= high:
        return Assessment("High", score)
    if score >= review:
        return Assessment("Review", score)
    return Assessment("Low", score)


def overall(results: list[Assessment], incomplete: bool = False) -> str:
    states = {result.state for result in results}
    if "High" in states:
        return "High"
    if incomplete or "Unknown" in states or "Review" in states or not states:
        return "Review"
    return "Low"


def combined_risk(email: Assessment | None, links: list[Assessment],
                  incomplete: bool = False) -> str:
    if email and email.state == "Review" and any(link.state == "Review" for link in links):
        return "High"
    return overall(([email] if email else []) + links, incomplete)


def defang(url: str) -> str:
    return url.replace("://", "[:]//").replace(".", "[.]")
