"""Model price table and cost calculation. Decimal throughout; unknown price -> None, never 0."""

import logging
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

PER_MILLION = Decimal(1_000_000)
COST_QUANTUM = Decimal("0.00000001")  # matches request_log.cost_usd Numeric(12, 8)


@dataclass(frozen=True)
class ModelPrice:
    input_per_mtok: Decimal
    output_per_mtok: Decimal
    cache_read_per_mtok: Decimal | None = None
    cache_write_per_mtok: Decimal | None = None


def _decimal(value: Any, *, field: str, model: str) -> Decimal | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int | float | str):
        raise ValueError(f"pricing: {model}.{field} must be a number, got {value!r}")
    # str() keeps the literal as written ("0.15", not 0.1499999...).
    try:
        price = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError(f"pricing: {model}.{field} is not a number: {value!r}") from exc
    if not price.is_finite():
        raise ValueError(f"pricing: {model}.{field} must be finite")
    if price < 0:
        raise ValueError(f"pricing: {model}.{field} must be >= 0")
    return price


class PriceTable:
    def __init__(
        self,
        models: dict[str, ModelPrice | None],
        *,
        updated_at: str | None = None,
        sources: dict[str, str] | None = None,
    ) -> None:
        # None value = placeholder entry (known model, price not filled in yet).
        self._models = models
        self.updated_at = updated_at
        self.sources = sources or {}
        self._warned: set[str] = set()

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PriceTable":
        models: dict[str, ModelPrice | None] = {}
        for name, entry in (data.get("models") or {}).items():
            entry = entry or {}
            unknown = set(entry) - {
                "input_per_mtok",
                "output_per_mtok",
                "cache_read_per_mtok",
                "cache_write_per_mtok",
            }
            if unknown:
                raise ValueError(f"pricing: unknown fields for {name}: {sorted(unknown)}")
            prices = {k: _decimal(v, field=k, model=name) for k, v in entry.items()}
            input_price, output_price = prices.get("input_per_mtok"), prices.get("output_per_mtok")
            if input_price is None or output_price is None:
                models[str(name)] = None
                continue
            models[str(name)] = ModelPrice(
                input_per_mtok=input_price,
                output_per_mtok=output_price,
                cache_read_per_mtok=prices.get("cache_read_per_mtok"),
                cache_write_per_mtok=prices.get("cache_write_per_mtok"),
            )
        updated_at = data.get("updated_at")
        return cls(
            models,
            updated_at=str(updated_at) if updated_at is not None else None,
            sources={str(k): str(v) for k, v in (data.get("sources") or {}).items()},
        )

    @classmethod
    def load(cls, path: Path) -> "PriceTable":
        with path.open(encoding="utf-8") as f:
            return cls.from_dict(yaml.safe_load(f) or {})

    @property
    def entries(self) -> dict[str, ModelPrice | None]:
        """All entries by name; None marks a placeholder (price not filled in)."""
        return dict(self._models)

    def match(self, model: str) -> str | None:
        """The price-table key for ``model``: exact name, else the longest prefix."""
        if model in self._models:
            return model
        prefixes = [name for name in self._models if model.startswith(name)]
        return max(prefixes, key=len) if prefixes else None

    def price(self, model: str) -> ModelPrice | None:
        key = self.match(model)
        price = self._models.get(key) if key is not None else None
        if price is None:
            self._warn_once(model, key)
        return price

    def cost(
        self,
        model: str,
        *,
        prompt_tokens: int,
        completion_tokens: int,
        cache_read_tokens: int = 0,
        cache_write_tokens: int = 0,
    ) -> Decimal | None:
        """USD cost, or None if the model has no (filled-in) price.

        ``prompt_tokens`` includes cache tokens (OpenAI and our Anthropic translation both
        report it that way); cache tokens are charged at their own rates when given.
        """
        price = self.price(model)
        if price is None:
            return None
        uncached = max(prompt_tokens - cache_read_tokens - cache_write_tokens, 0)
        cache_read_rate = price.cache_read_per_mtok
        cache_write_rate = price.cache_write_per_mtok
        total = (
            uncached * price.input_per_mtok
            + cache_read_tokens
            * (cache_read_rate if cache_read_rate is not None else price.input_per_mtok)
            + cache_write_tokens
            * (cache_write_rate if cache_write_rate is not None else price.input_per_mtok)
            + completion_tokens * price.output_per_mtok
        )
        return (total / PER_MILLION).quantize(COST_QUANTUM, rounding=ROUND_HALF_UP)

    def _warn_once(self, model: str, key: str | None) -> None:
        if model in self._warned:
            return
        self._warned.add(model)
        if key is None:
            logger.warning("No price for model %r; cost will be recorded as null", model)
        else:
            logger.warning(
                "Price for model %r (entry %r) is a placeholder; cost will be recorded as null",
                model,
                key,
            )
