"""Public-release audit: scan every file that would be published for private or sensitive strings.

    python scripts/release_audit.py                       # generic patterns only
    python scripts/release_audit.py --terms PRIVATE.txt   # plus exact private terms, one per line (keep that file OUTSIDE the repo)

Scans the files git would publish (tracked plus untracked, not ignored), text and binary alike (PNG metadata included).
Generic patterns: absolute local or server paths, e-mail addresses, IPv4 addresses, SSH targets, GPU UUIDs,
sha256-like hex strings, API-token prefixes, private-key blocks, and the private task-id format. Exit status 1 if anything is found.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

PATTERNS = {
    "windows absolute path": re.compile(r"\b[A-Za-z]:[\\/](?:Users|agent_project|home|data|runs)\b", re.I),
    "unix home or mount path": re.compile(r"(?<![\w.])/(?:home|mnt|root|scratch|data\d*|workspace)/[\w.-]+"),
    "e-mail address": re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"),
    "IPv4 address": re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
    "ssh target": re.compile(r"\bssh\s+(?:-\w+\s+)*[\w.-]+@[\w.-]+"),
    "GPU UUID": re.compile(r"\bGPU-[0-9a-f]{8}-[0-9a-f]{4}-", re.I),
    "sha256-like hex": re.compile(r"\b[0-9a-f]{64}\b"),
    "API token prefix": re.compile(r"\b(?:sk-[A-Za-z0-9]{16,}|hf_[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})"),
    "private key block": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "private task id": re.compile(r"\bt2v2?:G\d:\d{3,}"),
}
# Known public strings that match a generic pattern. Each entry: (pattern name, exact match, reason).
ALLOW = [
    ("IPv4 address", "127.0.0.1", "local endpoint in the HTTP backends"),
]


def png_text(data: bytes) -> str:
    """Text a PNG can carry: its tEXt / iTXt / zTXt chunks. The pixel data is compressed image, not text."""
    import struct
    import zlib
    out, i = [], 8
    while i + 8 <= len(data):
        n, kind = struct.unpack(">I4s", data[i:i + 8])
        body = data[i + 8:i + 8 + n]
        if kind == b"tEXt" or kind == b"iTXt":
            out.append(body.decode("latin-1"))
        elif kind == b"zTXt":
            key, _, rest = body.partition(b"\0")
            out.append(key.decode("latin-1") + " " + zlib.decompress(rest[1:]).decode("latin-1"))
        i += 12 + n
    return "\n".join(out)


def files() -> list[Path]:
    out = subprocess.run(["git", "ls-files", "-co", "--exclude-standard"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    return [ROOT / x for x in out.splitlines() if x and (ROOT / x).is_file()]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--terms", type=Path, help="file of exact private terms (one per line); keep it outside the repository")
    a = ap.parse_args()
    terms = []
    if a.terms:
        if a.terms.resolve().is_relative_to(ROOT):
            print("refusing: the private terms file must live outside the repository")
            return 2
        terms = [t.strip() for t in a.terms.read_text(encoding="utf-8").splitlines() if len(t.strip()) >= 4]
    allowed = {(n, m) for n, m, _ in ALLOW}
    findings, scanned = [], 0
    for f in files():
        if f.resolve() == Path(__file__).resolve():
            continue
        scanned += 1
        data = f.read_bytes()
        text = png_text(data) if f.suffix == ".png" else data.decode("utf-8", errors="replace")
        rel = f.relative_to(ROOT).as_posix()
        for name, rx in PATTERNS.items():
            for m in rx.finditer(text):
                if (name, m.group(0)) not in allowed:
                    findings.append((rel, name, m.group(0)[:80]))
        low = text.lower()
        for i, t in enumerate(terms):
            if t.lower() in low:
                findings.append((rel, "private term", f"term #{i + 1} of the terms file"))   # never echo the term itself
    print(f"scanned {scanned} files; generic patterns: {len(PATTERNS)}; private terms: {len(terms)}")
    for rel, name, what in findings:
        print(f"  FOUND  {rel}: {name}: {what}")
    print("PASS" if not findings else f"FAIL ({len(findings)} findings)")
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
