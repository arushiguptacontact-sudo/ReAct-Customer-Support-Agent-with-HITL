import pytest

from support_agent.llm import MissingAPIKeyError, get_llm


def test_missing_key_gives_a_clear_error(make_settings):
    with pytest.raises(MissingAPIKeyError, match="OPENROUTER_API_KEY"):
        get_llm(settings=make_settings())


def test_blank_key_from_env_counts_as_missing(make_settings, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "")
    assert make_settings().openrouter_api_key is None


def test_llm_points_at_openrouter(make_settings):
    settings = make_settings(openrouter_api_key="test-key", agent_model="vendor/agent")
    llm = get_llm(settings=settings)
    assert llm.model_name == "vendor/agent"
    assert str(llm.root_client.base_url).startswith("https://openrouter.ai/api/v1")
    assert get_llm("vendor/other", settings=settings, max_retries=0).max_retries == 0


def test_key_is_not_printed(make_settings):
    assert "test-key" not in repr(make_settings(openrouter_api_key="test-key"))
