import pytest

from mmo.config import MissingSecretError, get_secret, read_dotenv


def test_read_dotenv_parses_quotes_comments_and_export(tmp_path):
    env = tmp_path / ".env"
    env.write_text(
        "# comment\nexport A=1\nB='two words'\nC=\"x=y\"\nnot a pair\n\n",
        encoding="utf-8",
    )
    assert read_dotenv(env) == {"A": "1", "B": "two words", "C": "x=y"}


def test_read_dotenv_missing_file(tmp_path):
    assert read_dotenv(tmp_path / "nope.env") == {}


def test_environment_wins_over_dotenv(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("MMO_TEST_KEY=from-file\n", encoding="utf-8")
    monkeypatch.setenv("MMO_TEST_KEY", "from-env")
    assert get_secret("MMO_TEST_KEY", dotenv_path=env) == "from-env"


def test_dotenv_used_when_env_missing(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("MMO_TEST_KEY=from-file\n", encoding="utf-8")
    monkeypatch.delenv("MMO_TEST_KEY", raising=False)
    assert get_secret("MMO_TEST_KEY", dotenv_path=env) == "from-file"


def test_default_and_missing(tmp_path, monkeypatch):
    monkeypatch.delenv("MMO_TEST_KEY", raising=False)
    assert get_secret("MMO_TEST_KEY", default="d", dotenv_path=tmp_path / ".env") == "d"
    with pytest.raises(MissingSecretError):
        get_secret("MMO_TEST_KEY", dotenv_path=tmp_path / ".env")
