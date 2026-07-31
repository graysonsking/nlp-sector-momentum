"""Strategy configurations. Each exposes weights_fn(returns, date, **params)."""

from . import blended, momentum_only, sentiment_only

REGISTRY = {
    "momentum_only": momentum_only.weights_fn,
    "sentiment_only": sentiment_only.weights_fn,
    "blended": blended.weights_fn,
}

__all__ = ["REGISTRY", "momentum_only", "sentiment_only", "blended"]
