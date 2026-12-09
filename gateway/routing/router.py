from gateway.providers.base import Provider


class ModelNotFound(Exception):
    def __init__(self, model: str) -> None:
        super().__init__(f"The model `{model}` does not exist or is not served by this gateway.")
        self.model = model


class ProviderRegistry:
    """Maps model-name prefixes to providers; the longest matching prefix wins."""

    def __init__(self) -> None:
        self._by_prefix: dict[str, Provider] = {}

    def register(self, prefix: str, provider: Provider) -> None:
        if not prefix:
            raise ValueError("prefix must be non-empty")
        if prefix in self._by_prefix:
            raise ValueError(f"prefix {prefix!r} is already registered")
        self._by_prefix[prefix] = provider

    def resolve(self, model: str) -> Provider:
        matches = [p for p in self._by_prefix if model.startswith(p)]
        if not matches:
            raise ModelNotFound(model)
        return self._by_prefix[max(matches, key=len)]

    @property
    def prefixes(self) -> list[str]:
        return sorted(self._by_prefix)
