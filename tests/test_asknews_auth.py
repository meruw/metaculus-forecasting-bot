"""AskNews credentials: a single API key (newer accounts) or the older client id + secret pair."""

from __future__ import annotations

import pytest

from metaculus_bot.constants import ASKNEWS_API_KEY_ENV, ASKNEWS_CLIENT_ID_ENV, ASKNEWS_SECRET_ENV
from metaculus_bot.research import providers


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (ASKNEWS_API_KEY_ENV, ASKNEWS_CLIENT_ID_ENV, ASKNEWS_SECRET_ENV):
        monkeypatch.delenv(name, raising=False)


def test_nothing_set_means_not_configured() -> None:
    assert providers.asknews_auth_kwargs() is None


def test_the_api_key_alone_is_enough(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ASKNEWS_API_KEY_ENV, "key-123")
    assert providers.asknews_auth_kwargs() == {"api_key": "key-123"}


def test_the_client_pair_still_works(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ASKNEWS_CLIENT_ID_ENV, "client-abcdefgh-1")
    monkeypatch.setenv(ASKNEWS_SECRET_ENV, "shh")
    assert providers.asknews_auth_kwargs() == {"client_id": "client-abcdefgh-1", "client_secret": "shh"}


def test_the_api_key_wins_over_the_pair(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ASKNEWS_API_KEY_ENV, "key-123")
    monkeypatch.setenv(ASKNEWS_CLIENT_ID_ENV, "client")
    monkeypatch.setenv(ASKNEWS_SECRET_ENV, "shh")
    assert providers.asknews_auth_kwargs() == {"api_key": "key-123"}


def test_a_half_set_pair_is_not_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ASKNEWS_CLIENT_ID_ENV, "client")
    assert providers.asknews_auth_kwargs() is None


def test_the_auth_label_never_contains_a_secret() -> None:
    assert providers.asknews_auth_label({"api_key": "key-123"}) == "api_key"
    label = providers.asknews_auth_label({"client_id": "client-abcdefgh-1", "client_secret": "shh"})
    assert "shh" not in label
    assert "client-abcdefgh-1" not in label


def test_the_auto_choice_picks_asknews_with_only_the_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ASKNEWS_API_KEY_ENV, "key-123")
    _, name = providers._auto_provider_choice()
    assert name == "asknews"
