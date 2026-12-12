import pytest

from support_agent.config import Settings


@pytest.fixture
def make_settings(monkeypatch):
    """Build Settings that ignore the developer's real .env and shell variables."""
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)

    def _make(**overrides):
        return Settings(_env_file=None, **overrides)

    return _make
