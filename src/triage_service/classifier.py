"""A transparent multinomial Naive Bayes intent classifier.

No network, user-data collection, LLM calls or proprietary datasets.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
import re

from .training_data import EXAMPLES

_WORD = re.compile(r"[a-zа-яё0-9]{2,}", re.IGNORECASE)


def tokenize(text: str) -> list[str]:
    return _WORD.findall(text.lower())


@dataclass(frozen=True)
class Classification:
    category: str
    confidence: float
    requires_review: bool
    matches: tuple[str, ...]


class NaiveBayesTriage:
    def __init__(self, examples: dict[str, tuple[str, ...]] | None = None, alpha: float = 1.0):
        if alpha <= 0:
            raise ValueError("alpha must be positive")
        samples = EXAMPLES if examples is None else examples
        if len(samples) < 2 or any(not entries for entries in samples.values()):
            raise ValueError("Need at least two categories with non-empty examples")
        self.alpha = alpha
        self.counts = {category: Counter() for category in samples}
        self.documents: dict[str, int] = {}
        self.vocabulary: set[str] = set()
        for category, entries in samples.items():
            self.documents[category] = len(entries)
            for entry in entries:
                words = tokenize(entry)
                self.counts[category].update(words)
                self.vocabulary.update(words)
        self.total_documents = sum(self.documents.values())
        self.total_words = {category: sum(counter.values()) for category, counter in self.counts.items()}

    def classify(self, text: str, *, threshold: float = 0.68) -> Classification:
        if not text.strip():
            raise ValueError("text must not be empty")
        words = tokenize(text)
        known = [word for word in words if word in self.vocabulary]
        if not known:
            return Classification("other", 0.0, True, ())
        likelihoods: dict[str, float] = {}
        count_vocab = len(self.vocabulary)
        for category, counts in self.counts.items():
            value = math.log(self.documents[category] / self.total_documents)
            denominator = self.total_words[category] + self.alpha * count_vocab
            for word in known:
                value += math.log((counts[word] + self.alpha) / denominator)
            likelihoods[category] = value
        max_score = max(likelihoods.values())
        probabilities = {name: math.exp(score - max_score) for name, score in likelihoods.items()}
        norm = sum(probabilities.values())
        probabilities = {name: value / norm for name, value in probabilities.items()}
        category = max(sorted(probabilities), key=probabilities.get)
        confidence = probabilities[category]
        # Avoid treating boilerplate as strong evidence: require one characteristic token.
        indicative = [word for word in set(known) if self.counts[category][word] >= 1
                      and sum(self.counts[c][word] for c in self.counts if c != category)
                      < self.counts[category][word]]
        review = confidence < threshold or not indicative
        return Classification(
            category if not review else "other",
            round(confidence, 4),
            review,
            tuple(sorted(indicative)[:5]),
        )


MODEL = NaiveBayesTriage()
