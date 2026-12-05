"""Safety rails for the QA run: block every non-loopback network connection, strip API keys
from the environment, and redact secrets from anything written as evidence."""

from __future__ import annotations

import ipaddress
import os
import re
import socket
from typing import Any

SECRET_ENV = ("GROQ_API_KEY", "GEMINI_API_KEY", "HF_TOKEN", "OPENAI_API_KEY")
_SECRET_PATTERNS = [
    re.compile(r"gsk_[A-Za-z0-9]{10,}"),          # Groq
    re.compile(r"AIza[0-9A-Za-z_\-]{20,}"),       # Google
    re.compile(r"hf_[A-Za-z0-9]{20,}"),           # Hugging Face
    re.compile(r"(?i)(bearer\s+)[A-Za-z0-9_\-\.]{8,}"),
    re.compile(r"(?i)(x-goog-api-key['\"]?\s*[:=]\s*['\"]?)[A-Za-z0-9_\-]{8,}"),
]


class NetworkBlocked(RuntimeError):
    pass


def _loopback(host: str) -> bool:
    if host in ("localhost", "testserver"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


_real_connect = socket.socket.connect
_real_getaddrinfo = socket.getaddrinfo
attempts: list[str] = []


def _guarded_connect(self: socket.socket, address: Any) -> Any:
    host = address[0] if isinstance(address, tuple) else str(address)
    if self.family in (socket.AF_INET, socket.AF_INET6) and not _loopback(str(host)):
        attempts.append(f"connect {host}")
        raise NetworkBlocked(f"QA network guard: blocked connect to {host}")
    return _real_connect(self, address)


def _guarded_getaddrinfo(host: Any, *args: Any, **kw: Any) -> Any:
    h = host.decode() if isinstance(host, bytes) else str(host)
    if host is not None and not _loopback(h):
        attempts.append(f"dns {h}")
        raise NetworkBlocked(f"QA network guard: blocked DNS lookup of {h}")
    return _real_getaddrinfo(host, *args, **kw)


def install_network_guard() -> None:
    socket.socket.connect = _guarded_connect  # type: ignore[method-assign]
    socket.getaddrinfo = _guarded_getaddrinfo  # type: ignore[assignment]


def strip_secrets_from_env() -> dict[str, str]:
    saved = {k: os.environ.pop(k) for k in SECRET_ENV if k in os.environ}
    return saved


def redact(obj: Any) -> Any:
    if isinstance(obj, str):
        out = obj
        for key in SECRET_ENV:
            val = os.environ.get(key)
            if val and len(val) > 6:
                out = out.replace(val, "[REDACTED]")
        for pat in _SECRET_PATTERNS:
            out = pat.sub(lambda m: (m.group(1) if m.groups() else "") + "[REDACTED]", out)
        return out
    if isinstance(obj, dict):
        return {k: redact(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [redact(v) for v in obj]
    return obj
