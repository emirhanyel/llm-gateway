import pytest

from gateway.providers.fake import FakeProvider
from gateway.routing.router import ModelNotFound, ProviderRegistry


def test_resolves_by_prefix() -> None:
    registry = ProviderRegistry()
    fake = FakeProvider()
    registry.register("fake", fake)

    assert registry.resolve("fake-echo") is fake
    assert registry.resolve("fake") is fake


def test_longest_prefix_wins() -> None:
    registry = ProviderRegistry()
    general, specific = FakeProvider(), FakeProvider(fail_mode="429")
    registry.register("gpt-", general)
    registry.register("gpt-4o", specific)

    assert registry.resolve("gpt-4o-mini") is specific
    assert registry.resolve("gpt-3.5-turbo") is general


def test_unknown_model_raises_model_not_found() -> None:
    registry = ProviderRegistry()
    registry.register("fake", FakeProvider())

    with pytest.raises(ModelNotFound) as exc_info:
        registry.resolve("claude-x")

    assert exc_info.value.model == "claude-x"
    assert "claude-x" in str(exc_info.value)


def test_empty_registry_raises_model_not_found() -> None:
    with pytest.raises(ModelNotFound):
        ProviderRegistry().resolve("fake-echo")


def test_duplicate_prefix_rejected() -> None:
    registry = ProviderRegistry()
    registry.register("fake", FakeProvider())

    with pytest.raises(ValueError, match="already registered"):
        registry.register("fake", FakeProvider())


def test_empty_prefix_rejected() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        ProviderRegistry().register("", FakeProvider())


def test_prefixes_listed_sorted() -> None:
    registry = ProviderRegistry()
    registry.register("b", FakeProvider())
    registry.register("a", FakeProvider())

    assert registry.prefixes == ["a", "b"]
