from __future__ import annotations

from urllib.parse import quote

from mmo.config import get_secret


def credentials() -> tuple[str | None, dict | None]:
    url = get_secret("SUPABASE_URL", default="")
    key = get_secret("SUPABASE_SECRET_KEY", default="")
    if not (url and key):
        return None, None
    headers = {"apikey": key}
    if key.startswith("eyJ"):
        headers["Authorization"] = f"Bearer {key}"
    return url.rstrip("/"), headers


def upload(bucket: str, path: str, blob: bytes, content_type: str, timeout: int = 300):
    import requests

    url, headers = credentials()
    if not url:
        raise RuntimeError("SUPABASE_URL and SUPABASE_SECRET_KEY are needed for Storage")
    return requests.post(
        f"{url}/storage/v1/object/{bucket}/{quote(path)}",
        headers=dict(headers, **{"Content-Type": content_type, "x-upsert": "true"}),
        data=blob,
        timeout=timeout,
    )


def download(bucket: str, path: str, timeout: int = 300) -> bytes:
    import requests

    url, headers = credentials()
    if not url:
        raise RuntimeError("SUPABASE_URL and SUPABASE_SECRET_KEY are needed for Storage")
    r = requests.get(f"{url}/storage/v1/object/{bucket}/{quote(path)}", headers=headers, timeout=timeout)
    r.raise_for_status()
    return r.content
