import logging
from decimal import Decimal
from pathlib import Path

import pytest

from gateway.config import DEFAULT_PRICING_FILE
from gateway.observability.pricing import ModelPrice, PriceTable


def table(**models: dict[str, object] | None) -> PriceTable:
    return PriceTable.from_dict({"models": models})


@pytest.fixture
def prices() -> PriceTable:
    return table(
        **{
            "gpt-4o": {"input_per_mtok": 2.5, "output_per_mtok": 10},
            "gpt-4o-mini": {"input_per_mtok": "0.15", "output_per_mtok": "0.60"},
            "gpt-4o-mini-2024-07-18": {"input_per_mtok": 1, "output_per_mtok": 1},
            "claude-": {
                "input_per_mtok": 1,
                "output_per_mtok": 2,
                "cache_read_per_mtok": "0.1",
                "cache_write_per_mtok": "1.25",
            },
        }
    )


@pytest.mark.parametrize(
    ("model", "key"),
    [
        ("gpt-4o-mini-2024-07-18", "gpt-4o-mini-2024-07-18"),  # exact beats prefix
        ("gpt-4o-mini", "gpt-4o-mini"),
        ("gpt-4o-mini-2025-01-01", "gpt-4o-mini"),  # longest prefix wins
        ("gpt-4o-2024-08-06", "gpt-4o"),
        ("claude-anything", "claude-"),
        ("gpt-5", None),
        ("o3", None),
    ],
)
def test_match_exact_then_longest_prefix(prices: PriceTable, model: str, key: str | None) -> None:
    assert prices.match(model) == key


def test_cost_uses_decimal_math(prices: PriceTable) -> None:
    cost = prices.cost("gpt-4o-mini", prompt_tokens=1234, completion_tokens=567)

    # (1234 * 0.15 + 567 * 0.60) / 1e6 = 525.3 / 1e6
    assert cost == Decimal("0.00052530")
    assert isinstance(cost, Decimal)


def test_decimal_prices_are_exact() -> None:
    # 0.1 + 0.2 is not 0.3 in binary floating point; it must be here.
    prices = table(m={"input_per_mtok": 0.1, "output_per_mtok": 0.2})

    assert prices.cost("m", prompt_tokens=1_000_000, completion_tokens=1_000_000) == Decimal("0.3")
    assert prices.price("m") == ModelPrice(Decimal("0.1"), Decimal("0.2"))


def test_cost_is_quantized_to_eight_places(prices: PriceTable) -> None:
    cost = prices.cost("gpt-4o-mini", prompt_tokens=1, completion_tokens=0)

    assert cost == Decimal("0.00000015")
    assert cost is not None and cost.as_tuple().exponent == -8


def test_cache_tokens_use_their_own_prices(prices: PriceTable) -> None:
    # 1000 prompt tokens = 200 uncached + 600 cache read + 200 cache write
    cost = prices.cost(
        "claude-x",
        prompt_tokens=1000,
        completion_tokens=100,
        cache_read_tokens=600,
        cache_write_tokens=200,
    )

    # 200*1 + 600*0.1 + 200*1.25 + 100*2 = 710 per million
    assert cost == Decimal("0.00071000")


def test_missing_cache_price_falls_back_to_input_price(prices: PriceTable) -> None:
    cost = prices.cost("gpt-4o", prompt_tokens=1000, completion_tokens=0, cache_read_tokens=400)

    assert cost == Decimal("0.00250000")  # all 1000 tokens at the 2.5 input price


def test_unknown_model_is_none_with_one_warning(
    prices: PriceTable, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING):
        first = prices.cost("mystery-model", prompt_tokens=10, completion_tokens=10)
        second = prices.cost("mystery-model", prompt_tokens=10, completion_tokens=10)

    assert first is None and second is None  # never 0
    assert caplog.text.count("No price for model 'mystery-model'") == 1


def test_placeholder_entry_is_none_with_warning(
    pricing_file: Path, caplog: pytest.LogCaptureFixture
) -> None:
    prices = PriceTable.load(pricing_file)  # tests/conftest.py: gpt-4o-mini is null

    assert prices.entries["gpt-4o-mini"] is None
    assert prices.match("gpt-4o-mini-2024-07-18") == "gpt-4o-mini"
    with caplog.at_level(logging.WARNING):
        cost = prices.cost("gpt-4o-mini-2024-07-18", prompt_tokens=10, completion_tokens=10)

    assert cost is None  # never 0
    assert "placeholder" in caplog.text


def test_placeholder_with_only_one_price_is_still_a_placeholder(tmp_path: Path) -> None:
    path = tmp_path / "pricing.yaml"
    path.write_text(
        "models:\n  half-filled:\n    input_per_mtok: 1\n    output_per_mtok: null\n",
        encoding="utf-8",
    )

    prices = PriceTable.load(path)

    assert prices.entries == {"half-filled": None}
    assert prices.cost("half-filled", prompt_tokens=1, completion_tokens=1) is None


@pytest.mark.parametrize(
    "entry",
    [
        {"input_per_mtok": -1, "output_per_mtok": 1},
        {"input_per_mtok": "abc", "output_per_mtok": 1},
        {"input_per_mtok": True, "output_per_mtok": 1},
        {"input_per_mtok": "inf", "output_per_mtok": 1},
        {"input_per_mtok": 1, "output_per_mtok": 1, "typo_per_mtok": 1},
    ],
)
def test_invalid_entries_rejected(entry: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="pricing"):
        table(m=entry)


def test_shipped_pricing_file_invariants() -> None:
    """Checks only what must hold for any version of the shipped file, so filling in or
    changing real prices never breaks the tests."""
    prices = PriceTable.load(DEFAULT_PRICING_FILE)

    assert prices.sources
    assert all(url.startswith("https://") for url in prices.sources.values())
    assert prices.updated_at
    assert prices.entries
    for name, price in prices.entries.items():
        if price is None:  # placeholder
            continue
        for field_name, value in vars(price).items():
            if value is None:  # optional cache price not given
                continue
            assert isinstance(value, Decimal), (name, field_name)
            assert value.is_finite() and value >= 0, (name, field_name)


def test_shipped_fake_prices_unchanged() -> None:
    prices = PriceTable.load(DEFAULT_PRICING_FILE)

    assert prices.entries["fake-"] == ModelPrice(
        input_per_mtok=Decimal("1"),
        output_per_mtok=Decimal("2"),
        cache_read_per_mtok=Decimal("0.1"),
        cache_write_per_mtok=Decimal("1.25"),
    )
