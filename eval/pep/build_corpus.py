"""Build the frozen, plain-text corpus from a pinned official PEP source checkout.

Uses only documents explicitly dedicated to the public domain/CC0. It does not
expand reStructuredText directives, include other linked sources, or index
metadata such as contributor contact information.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess

SOURCE = "https://github.com/python/peps"
REVISION = "28335deee7de38c3aca2e76054e42355fc751917"
HERE = Path(__file__).resolve().parent
LICENSE_SECTION = re.compile(
    r"^Copyright[ \t]*\r?\n[=\-]{3,}[ \t]*\r?\n(.*?)(?=^\w[^\n]*\n[=\-]{3,}\n|\Z)",
    re.MULTILINE | re.DOTALL,
)
PUBLIC_DOMAIN = re.compile(
    r"placed\s+in\s+the\s+public\s+domain|dedicated\s+to\s+the\s+public\s+domain|CC0",
    re.IGNORECASE,
)
EXCEPTION = re.compile(r"\b(except|excludes?|third-party|unless otherwise)\b", re.I)


def read_source(checkout: Path, stem: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(checkout), "show", f"{REVISION}:peps/{stem}.rst"],
        text=True,
        encoding="utf-8",
    )


def convert(n: int, checkout: Path) -> dict:
    stem = f"pep-{n:04d}"
    raw = read_source(checkout, stem)
    metadata, text = raw.split("\n\n", maxsplit=1)
    title = re.search(r"^Title: +(.+)$", metadata, re.MULTILINE)
    license_match = LICENSE_SECTION.search(text)
    if not title or not license_match:
        raise ValueError(f"Missing title or copyright statement: {stem}")
    license_text = re.sub(r"\s+", " ", license_match.group(1)).strip()
    if not PUBLIC_DOMAIN.search(license_text) or EXCEPTION.search(license_text):
        raise ValueError(
            f"Not a plain public-domain/CC0 dedication: {stem}: {license_text!r}"
        )
    text = text[: license_match.start()] + "\n" + text[license_match.end() :]
    text = re.sub(r"^([=\-*~^_])\1{2,}[ \t]*$", "", text, flags=re.MULTILINE)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return {
        "id": stem,
        "title": title.group(1),
        "url": f"https://peps.python.org/{stem}/",
        "text": text,
        "license": license_text,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-checkout", type=Path, required=True)
    parser.add_argument("--allowlist", type=Path, default=HERE / "allowlist.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    numbers = json.loads(args.allowlist.read_text(encoding="utf-8"))
    if not 50 <= len(set(numbers)) == len(numbers) <= 100:
        raise ValueError("Expected 50–100 unique PEP numbers")
    rows = [convert(n, args.source_checkout) for n in numbers]
    args.output.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows
        ),
        encoding="utf-8",
    )
    print(f"{len(rows)} explicitly public-domain/CC0 documents from {REVISION}")


if __name__ == "__main__":
    main()
