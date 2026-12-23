"""Small local retrieval model. Only selects verified scorecard explanations."""

from functools import lru_cache
from typing import Any

TOPICS = {
    "accuracy": "accuracy how accurate reliable directional skill predict right wins forecast "
    "flat unchanged baseline predictions probability brier calibration",
    "range": "width wide wider widen range band interval volatility forecast high upper coverage",
    "regime": "trend trending volume unusual state market regime volatile rising falling indicators",
    "risk": "risk loss downside dip low crash dropped touch breach lower drawdown danger",
    "availability": "recording recorder availability missed data how many calls stale delay late",
    "compare": "compare outperform versus bitcoin btc beat relative strength other coins",
    "book": "book liquidity walls bid ask orders support resistance depth spread",
}


@lru_cache(maxsize=1)
def _index() -> tuple[Any, Any]:
    from sklearn.feature_extraction.text import TfidfVectorizer

    model = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
    return model, model.fit_transform(TOPICS.values())


def topic(question: str) -> str:
    model, docs = _index()
    scores = (docs @ model.transform([question]).T).toarray().ravel()
    return list(TOPICS)[int(scores.argmax())] if scores.max() >= 0.13 else "unknown"
