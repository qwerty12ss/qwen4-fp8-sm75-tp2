"""Offline checks for the overlay, fixed cache profiles and optional models."""
import argparse
import hashlib
import json
from pathlib import Path
import runpy

from launch import ROOT, PROFILES, config


def check_models(root):
    for kind in ("target", "draft"):
        lines = (ROOT / f"{kind}.sha256").read_text().splitlines()
        for line in lines:
            digest, path = line.split()
            with (root / kind / path).open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                    raise ValueError(f"Bad model file {kind}/{path}")
        print(f"{kind}: verified {len(lines)} files")


def verify():
    paths = runpy.run_path(str(ROOT / "warm.py"))["paths"]
    for k, (kv, extra) in PROFILES.items():
        a, b = [config(k, arm) for arm in "AB"]
        assert {x for x in a if a[x] != b[x]} == {"HYBRID_TREE", "HYBRID_COOP"}
        assert int(a["KV_BYTES"]) == kv
        profile = json.loads((ROOT / "profiles" / f"{k}.json").read_text())
        dec, pre = profile["decode"], profile["prefill"]
        assert len(dec["cap"]) == len(dec["seed"]) == len(pre["cap"]) == len(pre["order"]) == 40
        assert pre["full"] == 0 and 0 not in dec["resident"]
        assert len(set(dec["resident"])) == {256: 38, 512: 34}[k]
        assert dec["more"] == extra
        slots = len(dec["resident"]) * 256 + extra
        assert sum(dec["cap"]) == slots == sum(pre["cap"]) - 256
        assert pre["cap"][0] == pre["cap"][-1] == 256
        source = [{} for _ in range(40)]
        offset = 0
        for layer in range(40):
            order, n = pre["order"][layer], pre["cap"][layer]
            assert sorted(order) == list(range(256)) and 192 <= n <= 256
            seed = dec["seed"][layer]
            assert set(seed) <= set(order)
            assert len(set(seed)) == len(seed) == dec["cap"][layer] >= 64
            if layer:
                source[layer] = {e: offset + i for i, e in enumerate(order[:n])}
                offset += n
        assert offset == slots
        paths(dec, source)
        print(f"{k}K: {slots} decode slots and {slots+256} prefill slots")
    for name, (_, after) in json.loads((ROOT / "vllm.json").read_text()).items():
        path = ROOT / ".build/site" / name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == after, name
    print("Overlay OK")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    p = argparse.ArgumentParser()
    p.add_argument("--models", type=Path, help="directory containing target/ and draft/")
    args = p.parse_args()
    verify()
    if args.models:
        check_models(args.models)
