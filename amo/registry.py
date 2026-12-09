"""Does an image tag or a wheel version exist? Read-only HTTP; nothing is pulled.

Supported: Docker Hub (`ns/repo:tag`, `repo:tag` = library/), nvcr.io and ghcr.io (anonymous v2 token flow,
then a manifest HEAD), and PyPI (`name==version`). Returns (exists: bool|None, detail). None means the
registry could not be asked (network, auth); that is never treated as "exists".
"""
from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Callable

UA = "automated-model_optimizer/0.1 (registry check)"
ACCEPT = ", ".join([
    "application/vnd.oci.image.index.v1+json",
    "application/vnd.docker.distribution.manifest.list.v2+json",
    "application/vnd.oci.image.manifest.v1+json",
    "application/vnd.docker.distribution.manifest.v2+json",
])

# (method, url, headers) -> (status, body bytes). Tests replace it.
Fetcher = Callable[[str, str, dict], tuple[int, bytes]]


def _urllib_fetch(method: str, url: str, headers: dict) -> tuple[int, bytes]:
    req = urllib.request.Request(url, method=method, headers={"User-Agent": UA, **headers})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return r.status, (r.read() if method != "HEAD" else b"")
    except urllib.error.HTTPError as e:
        return e.code, b""


fetch: Fetcher = _urllib_fetch


def split_image(image: str) -> tuple[str, str, str]:
    """'nvcr.io/nvidia/x:1' -> ('nvcr.io', 'nvidia/x', '1'); 'lmsysorg/sglang:v1' -> ('docker.io', 'lmsysorg/sglang', 'v1')."""
    if "@" in image:
        raise ValueError(f"digest references are not supported here: {image}")
    name, sep, tag = image.rpartition(":")
    if not sep or "/" in tag:
        raise ValueError(f"image {image!r} has no tag; untagged images are refused")
    first = name.split("/", 1)[0]
    if "." in first or ":" in first or first == "localhost":
        registry, repo = name.split("/", 1)
    else:
        registry, repo = "docker.io", name if "/" in name else f"library/{name}"
    return registry, repo, tag


def image_exists(image: str) -> tuple[bool | None, str]:
    try:
        registry, repo, tag = split_image(image)
    except ValueError as e:
        return False, str(e)
    try:
        if registry == "docker.io":
            st, _ = fetch("GET", f"https://hub.docker.com/v2/repositories/{repo}/tags/{urllib.parse.quote(tag)}", {})
            return _status(st, f"docker hub {repo}:{tag}")
        if registry in ("nvcr.io", "ghcr.io"):
            token_url = (f"https://nvcr.io/proxy_auth?scope=repository:{repo}:pull" if registry == "nvcr.io"
                         else f"https://ghcr.io/token?scope=repository:{repo}:pull")
            st, body = fetch("GET", token_url, {})
            if st != 200:
                return None, f"{registry} token request returned HTTP {st}"
            token = json.loads(body or b"{}").get("token") or json.loads(body or b"{}").get("access_token")
            if not token:
                return None, f"{registry} returned no anonymous token"
            st, _ = fetch("HEAD", f"https://{registry}/v2/{repo}/manifests/{tag}",
                          {"Authorization": f"Bearer {token}", "Accept": ACCEPT})
            return _status(st, f"{registry} {repo}:{tag}")
        return None, f"registry {registry} is not supported by this checker"
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as e:
        return None, f"could not reach the registry: {type(e).__name__}: {e}"


def wheel_exists(spec: str) -> tuple[bool | None, str]:
    name, sep, version = spec.partition("==")
    if not sep or not name or not version:
        return False, f"wheel spec {spec!r} must be name==version"
    try:
        st, _ = fetch("GET", f"https://pypi.org/pypi/{name}/{version}/json", {})
        return _status(st, f"pypi {name}=={version}")
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        return None, f"could not reach PyPI: {type(e).__name__}: {e}"


def _status(st: int, what: str) -> tuple[bool | None, str]:
    if st == 200:
        return True, f"{what}: exists"
    if st == 404:
        return False, f"{what}: not found (HTTP 404)"
    return None, f"{what}: HTTP {st}"
