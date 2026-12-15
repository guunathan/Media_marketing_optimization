from __future__ import annotations

import os
from pathlib import Path


class MissingSecretError(RuntimeError):
    pass


def read_dotenv(path: str | Path = ".env") -> dict[str, str]:
    path = Path(path)
    if not path.is_file():
        return {}
    values: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip().removeprefix("export ").strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        values[key] = value
    return values


def _colab_secret(name: str) -> str | None:
    try:
        from google.colab import userdata
    except ImportError:
        return None
    try:
        return userdata.get(name)
    except Exception:
        return None


def get_secret(name: str, default: str | None = None, dotenv_path: str | Path = ".env") -> str:
    value = os.environ.get(name)
    if not value:
        value = _colab_secret(name)
    if not value:
        value = read_dotenv(dotenv_path).get(name)
    if value:
        return value
    if default is not None:
        return default
    raise MissingSecretError(f"{name} is not set. Add it to the environment, a .env file, or Colab Secrets.")
