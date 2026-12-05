"""Parse a server-sent event stream body into the list of event payloads."""

from __future__ import annotations

import json


def events_of(sse_text: str) -> list[dict]:
    out = []
    for block in sse_text.split("\n\n"):
        for line in block.splitlines():
            if line.startswith("data: "):
                out.append(json.loads(line[6:]))
    return out
