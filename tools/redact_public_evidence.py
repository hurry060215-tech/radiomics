"""Redact named historical receipts and audit the entire public source tree.

Only the declared evidence derivatives may be rewritten. The wider scan is
read-only and never prints the path value that triggered it.
"""

import argparse
import gzip
import hashlib
import io
import json
import re
import subprocess
from pathlib import Path

JSON_STRING = re.compile(r'"(?:[^"\\]|\\.)*"')
ABSOLUTE_PATH = re.compile(r"(?<![\w:/])(?:[A-Za-z]:[\\/]|\\\\[^\\/\s]+[\\/]|/)(?:[^\s\"'<>|;,]*)")
# Outside receipts a bare slash can be a switch, a route or mathematics.
# Check local drive letters, UNC shares and conventional private POSIX roots.
LOCAL_ROOT = re.compile(
    r"(?<![\w:/])(?:[a-z]:[\\/]+(?=[\w. -])|\\\\[\w.-]+[\\/][\w.-]+[\\/]"
    r"|/(?:home|users|root|private|mnt|media|tmp|workspaces|var/(?:tmp|folders)|opt)/"
    r"(?!python/\$\{py_tag\}))",
    re.IGNORECASE,
)
# Build products are not sources in an unpacked sdist. A Git checkout uses the
# actual index, so tracked files are checked even if their names match these.
GENERATED = {".git", ".mypy_cache", ".pytest_cache", ".ruff_cache", "__pycache__", ".venv"}


def redact_string(value):
    def replace(match):
        path = match.group(0)
        parts = re.split(r"[\\/]+", path.rstrip("\\/"))
        # Remove account names as well as the machine root.
        home = len(parts) >= 2 and parts[1].lower() in ("users", "home")
        skip = 3 if home or path.startswith("\\\\") else 2
        suffix = "/".join(parts[skip:])
        return "$WORKDIR" + ("/" + suffix if suffix else "")

    return ABSOLUTE_PATH.sub(replace, value)


def redact_text(text):
    def replace(match):
        original = json.loads(match.group(0))
        redacted = redact_string(original)
        return match.group(0) if redacted == original else json.dumps(redacted, ensure_ascii=False)

    return JSON_STRING.sub(replace, text)


def observations(text):
    """Identity of all non-string JSON bytes, including exact number spellings."""
    return hashlib.sha256(JSON_STRING.sub('""', text).encode("utf-8")).hexdigest()


def sources(root):
    """Inspect tracked working bytes, or distributed files in a source tarball."""
    if (root / ".git").exists():
        names = subprocess.check_output(["git", "-C", str(root), "ls-files", "-z"])
        for name in names.decode("utf-8").split("\0"):
            if name and (root / name).exists():
                yield root / name
    else:
        for path in root.rglob("*"):
            parts = path.relative_to(root).parts
            if parts[0] in ("target", "build", "artifacts", "dist", ".build-tools"):
                continue
            if path.is_file() and not GENERATED.intersection(parts):
                yield path


def path_leak(path):
    """Read UTF-8 or gzip text, decoding escaped JSON keys and values."""
    data = path.read_bytes()
    if data.startswith(b"\x1f\x8b"):
        data = gzip.decompress(data)
    if b"\0" in data:
        return False
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return False
    if any(ext in path.suffixes for ext in (".json", ".jsonl", ".ipynb")):
        for token in JSON_STRING.finditer(text):
            try:
                value = json.loads(token.group())
            except json.JSONDecodeError:
                return bool(LOCAL_ROOT.search(text))
            if LOCAL_ROOT.search(value):
                return True
        return False
    return bool(LOCAL_ROOT.search(text))


def scan(root):
    problems = []
    for path in sources(root):
        if not path.resolve().is_relative_to(root):
            problems.append(path.relative_to(root).as_posix() + ": external symlink")
        elif path_leak(path):
            problems.append(path.relative_to(root).as_posix() + ": machine-local path")
    return problems


def unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Redaction would collide with an existing JSON key.")
    return result


def compressed(data):
    result = io.BytesIO()
    with gzip.GzipFile(fileobj=result, mode="wb", mtime=0) as stream:
        stream.write(data)
    return result.getvalue()


def derivative(path, raw):
    text = (gzip.decompress(raw) if path.suffix == ".gz" else raw).decode("utf-8")
    if path.suffix in (".md", ".txt"):
        redacted = redact_string(text)
        digest = hashlib.sha256(redacted.encode()).hexdigest()
    else:
        redacted = redact_text(text)
        if ".jsonl" in path.suffixes:
            for line in redacted.splitlines():
                if line.strip():
                    json.loads(line, object_pairs_hook=unique)
        else:
            json.loads(redacted, object_pairs_hook=unique)
        digest = observations(text)
        if digest != observations(redacted):
            raise AssertionError("Non-string evidence bytes changed.")
    if text == redacted:
        return raw, digest
    data = redacted.encode("utf-8")
    return (compressed(data) if path.suffix == ".gz" else data), digest


def process(root, check=False):
    root = Path(root).resolve()
    manifest_path = root / "docs/public-evidence-manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    pending = []
    failures = []
    sdist = not (root / ".git").exists() and (root / "PKG-INFO").is_file()
    for record in manifest["files"]:
        name = record["public_path"]
        path = (root / name).resolve()
        if not path.is_relative_to(root) or path == manifest_path:
            raise ValueError("Evidence derivative escapes its declared root.")
        if (
            sdist
            and record.get("source_only")
            and name.startswith("golden/public_ct_v1/")
            and not path.exists()
        ):
            continue
        raw = path.read_bytes()
        data, digest = derivative(path, raw)
        if (
            hashlib.sha256(raw).hexdigest() != record["public_sha256"]
            or len(raw) != record["public_bytes"]
        ):
            failures.append(name + ": manifest identity mismatch")
        if check:
            if data != raw:
                failures.append(name + ": absolute filesystem path")
            if not record.get("values_unchanged") or record.get("observation_sha256") != digest:
                failures.append(name + ": missing observation identity")
            if (
                record.get("public_uncompressed_sha256")
                and hashlib.sha256(gzip.decompress(raw)).hexdigest()
                != record["public_uncompressed_sha256"]
            ):
                failures.append(name + ": uncompressed identity mismatch")
            continue
        record.update(
            public_sha256=hashlib.sha256(data).hexdigest(),
            public_bytes=len(data),
            values_unchanged=True,
            observation_sha256=digest,
            redaction=(
                "Local prefixes replaced by $WORKDIR. Digest covers redacted text."
                if path.suffix in (".md", ".txt")
                else "Absolute filesystem path prefixes replaced with $WORKDIR; non-string bytes"
                " and observation order unchanged."
            ),
        )
        if path.suffix == ".gz":
            record["public_uncompressed_sha256"] = hashlib.sha256(gzip.decompress(data)).hexdigest()
        pending.append((path, data))
    if check:
        failures.extend(scan(root))
    if failures:
        for failure in failures:
            print(failure)
        return False
    if check:
        return True
    for path, data in pending:
        if path.read_bytes() != data:
            path.write_bytes(data)
    manifest_path.write_bytes(
        (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    )
    print(f"Validated {len(pending)} evidence derivatives and their path replacements.")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    return 0 if process(args.root, args.check) else 1


if __name__ == "__main__":
    raise SystemExit(main())
