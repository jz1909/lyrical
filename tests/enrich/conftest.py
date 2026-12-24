import json
from types import SimpleNamespace
from typing import Any

import pytest


class FakeOpenAI:
    """Stands in for the OpenAI client: records each call, replies with canned JSON."""

    def __init__(self) -> None:

        self.responses = self
        self.calls: list[dict[str, Any]] = []
        self.translations: list[dict[str, Any]] = []

    def reply_with(self, english: list[str], numbers: list[int] | None = None) -> None:

        numbers = numbers or list(range(1, len(english) + 1))
        self.translations = [
            {"line": n, "english": e} for n, e in zip(numbers, english, strict=True)
        ]

    def create(self, **kwargs: Any) -> SimpleNamespace:

        self.calls.append(kwargs)
        return SimpleNamespace(output_text=json.dumps({"translations": self.translations}))


@pytest.fixture
def fake_openai() -> FakeOpenAI:

    return FakeOpenAI()
