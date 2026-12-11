"""Build a disposable vLLM tree. Never modify site-packages."""
import argparse
import concurrent.futures
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import time
import urllib.request

root = Path(__file__).resolve().parent
build = root / ".build"
rev = "2582038be933811be79ea593e87638ebe423ecee"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def fetch(line):
    digest, name = line.split()
    dest = build / "seppia" / name
    if dest.is_file() and sha(dest.read_bytes()) == digest:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://raw.githubusercontent.com/sfumato-ai/seppia/{rev}/{name}"
    for i in range(4):
        try:
            with urllib.request.urlopen(url, timeout=40) as response:
                data = response.read()
            if sha(data) != digest:
                raise ValueError(f"Unexpected SHA-256 for {name}")
            dest.write_bytes(data)
            return
        except OSError:
            if i == 3:
                raise
            time.sleep(2**i)


def patched(data, diff):
    # Apply only to the exact source, without offsets or fuzz.
    lines = data.decode().splitlines(keepends=True)
    result = []
    cursor = 0
    for line in diff.splitlines(keepends=True):
        if line.startswith("@@ "):
            pos = int(re.match(r"@@ -(\d+)", line)[1]) - 1
            if pos < cursor:
                raise ValueError("Overlapping hunks")
            result.extend(lines[cursor:pos])
            cursor = pos
        elif line.startswith((" ", "-", "+")):
            if line[0] in " -":
                if lines[cursor] != line[1:]:
                    raise ValueError("Mismatched hunk")
                cursor += 1
            if line[0] in " +":
                result.append(line[1:])
        else:
            raise ValueError("Invalid diff")
    return "".join(result + lines[cursor:]).encode()


def overlay(pkg):
    hashes = json.loads((root / "vllm.json").read_text())
    parts = re.split(r"(?m)^--- a/(.+)\n\+\+\+ b/.+\n", (root / "vllm.patch").read_text())
    diffs = dict(zip(parts[1::2], parts[2::2]))
    if set(diffs) != set(hashes):
        raise ValueError("Patch manifest mismatch")
    outputs = {}
    for name, (before, after) in hashes.items():
        data = (pkg.parent / name).read_bytes()
        if sha(data) != before:
            raise ValueError(f"{name} differs from weicj v0.3.5-post4")
        outputs[name] = patched(data, diffs[name])
        if sha(outputs[name]) != after:
            raise ValueError(f"{name} failed final check")
        compile(outputs[name], name, "exec")
    site = build / "site"
    if pkg == site / "vllm" or site in pkg.parents:
        raise ValueError("Unset the build PYTHONPATH first")
    if site.exists():
        shutil.rmtree(site)
    shutil.copytree(pkg, site / "vllm", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for name, data in outputs.items():
        (site / name).write_bytes(data)
    print(f"Verified {len(outputs)} vLLM files", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--vllm", type=Path, help="pristine vllm package directory")
    args = p.parse_args()
    pkg = args.vllm or Path(importlib.util.find_spec("vllm").origin).parent
    os.umask(0o077)
    build.mkdir(exist_ok=True)
    (root / "runtime").unlink(missing_ok=True)
    overlay(pkg.resolve())
    with concurrent.futures.ThreadPoolExecutor(4) as workers:
        list(workers.map(fetch, (root / "seppia.sha256").read_text().splitlines()))
