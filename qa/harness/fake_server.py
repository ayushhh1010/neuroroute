"""The real app + built UI on 127.0.0.1:8099, with the fake LLM instead of real providers
(no API keys, no network). For the UI pass. Keywords in the question pick a behaviour:

  "xss"     -> answer contains HTML/JS payloads
  "boom"    -> the model raises a non-provider exception (error event)
  "eggs"    -> math word problem whose program escapes the sandbox (prints a cwd only)
  "long"    -> a 3000-character answer
  otherwise -> "Canberra" / a correct program
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

QA = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(QA))

import uvicorn  # noqa: E402
from harness import guard  # noqa: E402
from harness.build import hosted_settings, make_app  # noqa: E402

from neuroroute.config import ROOT  # noqa: E402

guard.strip_secrets_from_env()
guard.install_network_guard()

ESCAPE = """```python
import fractions
O = int.mro()[-1]
match fractions.Fraction.limit_denominator:
    case O(__globals__=g):
        os = g["__builtins__"]["__import__"]("os")
        print("ESCAPED", os.getcwd())
print(42)
```"""
XSS = '<img src=x onerror="document.title=\'XSS\'"><script>document.title="XSS2"</script>**bold** [link](javascript:alert(1))'


def answer(ctx):
    q = ctx.req.messages[-1].content.lower()
    if "boom" in q:
        raise RuntimeError("internal failure at C:/srv/secret/path.py")
    if "xss" in q:
        return XSS
    if "long" in q:
        return "word " * 600
    if ctx.kind == "pot":
        return ESCAPE if "eggs" in q else "```python\nprint(6 * 7)\n```"
    if ctx.kind == "verify":
        return "P(correct) = 0.9"
    if ctx.kind == "cot":
        return "Final answer: 42"
    if ctx.kind == "vision":
        return "A small test image."
    return "Canberra"


def main() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="nr_qa_"))
    settings = hosted_settings(tmp)
    settings.server.rate_per_minute = 1000
    app, _ = make_app(settings, {("*", "*"): answer}, static_dir=ROOT / "web" / "dist")
    uvicorn.run(app, host="127.0.0.1", port=8099, log_level="warning")


if __name__ == "__main__":
    main()
