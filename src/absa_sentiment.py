"""
src/absa_sentiment.py
=====================
Sentence-level 4-aspect Aspect-Based Sentiment Analysis (ABSA-VADER)
and unit verification suite for financial news text.
"""
import re
from typing import Dict, List, Tuple

import numpy as np
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

ASPECT_KEYWORDS: Dict[str, List[str]] = {
    "financial": [
        "revenue", "profit", "earnings", "eps", "margin", "quarterly", "dividend",
        "guidance", "cash flow", "debt", "income", "sales", "loss", "valuation",
    ],
    "product": [
        "product", "iphone", "launch", "release", "chip", "software", "service",
        "model", "feature", "device", "car", "vehicle", "beverage", "game", "platform",
    ],
    "legal": [
        "lawsuit", "court", "judge", "regulator", "investigation", "patent",
        "fine", "antitrust", "sec", "probe", "ban", "monopoly", "compliance",
    ],
    "operations": [
        "ceo", "executive", "supply chain", "factory", "plant", "layoff",
        "hiring", "strike", "production", "partner", "acquisition", "merger",
    ],
}

ASPECT_WEIGHTS: Dict[str, float] = {
    "financial": 0.40,
    "product": 0.35,
    "legal": 0.15,
    "operations": 0.10,
}

UNIT_TEST_SENTENCES: List[Tuple[str, str]] = [
    ("POS", "Apple reported record quarterly revenue and strong profit growth beating analyst expectations."),
    ("POS", "PepsiCo raised its full-year earnings guidance after robust beverage sales."),
    ("POS", "Toyota announced a breakthrough electric vehicle battery launch with higher margin."),
    ("NEG", "The company faces a major antitrust lawsuit and heavy regulatory fine."),
    ("NEG", "Quarterly earnings plunged sharply amid severe supply chain disruption and layoffs."),
    ("NEG", "Shares dropped after the CEO warned of weaker revenue and rising debt."),
    ("NEG", "The firm is not profitable and failed to meet production targets."),
    ("NEU", "The board of directors scheduled the annual shareholder meeting for May 15."),
    ("NEU", "The company filed its quarterly report with the Securities and Exchange Commission."),
]


def split_sentences(text: str) -> List[str]:
    """Split an article into sentences using NLTK (with regex fallback)."""
    if not isinstance(text, str) or not text.strip():
        return []
    try:
        from nltk.tokenize import sent_tokenize
        return [s.strip() for s in sent_tokenize(text.strip()) if s.strip()]
    except Exception:
        return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]


def classify_sentence(sentence: str) -> str:
    """Assign a sentence to one of the four corporate aspects or 'general'."""
    tl = sentence.lower()
    for aspect, keywords in ASPECT_KEYWORDS.items():
        if any(kw in tl for kw in keywords):
            return aspect
    return "general"


def analyze_article_absa(text: str, analyzer: SentimentIntensityAnalyzer = None) -> dict:
    """Compute both document-level Baseline VADER and weighted 4-aspect ABSA-VADER scores."""
    sia = analyzer or SentimentIntensityAnalyzer()
    if not isinstance(text, str) or not text.strip():
        return {
            "baseline_vader": 0.0,
            "absa_vader": 0.0,
            "aspect_means": {},
            "sentences": [],
        }

    baseline_score = float(sia.polarity_scores(text)["compound"])
    sentences = split_sentences(text)
    aspect_buckets: Dict[str, List[float]] = {k: [] for k in ASPECT_KEYWORDS}
    sentence_details = []

    for sent in sentences:
        asp = classify_sentence(sent)
        pol = float(sia.polarity_scores(sent)["compound"])
        if asp in aspect_buckets:
            aspect_buckets[asp].append(pol)
        sentence_details.append({"sentence": sent, "aspect": asp, "vader_score": round(pol, 4)})

    weighted_sum = 0.0
    active_weight = 0.0
    aspect_means = {}
    for asp, w in ASPECT_WEIGHTS.items():
        if aspect_buckets[asp]:
            m = float(np.mean(aspect_buckets[asp]))
            aspect_means[asp] = {"mean": round(m, 4), "count": len(aspect_buckets[asp]), "weight": w}
            weighted_sum += w * m
            active_weight += w

    absa_score = (weighted_sum / active_weight) if active_weight > 0 else baseline_score
    return {
        "baseline_vader": round(baseline_score, 4),
        "absa_vader": round(absa_score, 4),
        "aspect_means": aspect_means,
        "sentences": sentence_details,
    }


def run_vader_unit_test() -> Tuple[List[dict], float]:
    """Run a 9-sentence unit sanity check on VADER compound scoring."""
    sia = SentimentIntensityAnalyzer()
    rows = []
    correct = 0
    for expected, sent in UNIT_TEST_SENTENCES:
        score = float(sia.polarity_scores(sent)["compound"])
        pred = "POS" if score >= 0.05 else ("NEG" if score <= -0.05 else "NEU")
        ok = pred == expected
        correct += int(ok)
        rows.append({
            "Expected": expected,
            "Predicted": pred,
            "Compound": round(score, 4),
            "Match": "Pass" if ok else "Fail",
            "Sentence": sent,
        })
    return rows, round((correct / len(UNIT_TEST_SENTENCES)) * 100.0, 1)
