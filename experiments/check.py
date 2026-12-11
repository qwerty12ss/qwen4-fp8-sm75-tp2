"""Check archived tables and recompute the paired FP8 comparison without a GPU."""

import csv
from itertools import product
from pathlib import Path
from statistics import median


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(name, size, keys):
    with Path(__file__).with_name(name + ".csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == size, f"{name} row count")
    result = {}
    for row in rows:
        require(None not in row and None not in row.values(), f"{name} row width")
        key = tuple(row[k] for k in keys.split())
        require(key not in result, f"{name} duplicate {key}")
        result[key] = row
    return result


def check_archive():
    read("memory", 37, "id k task")
    formats = read("formats", 44, "engine k task")
    mismatches = {k for k, v in formats.items() if v["matched_reference_ids"] != "True"}
    require(mismatches == {("weicj-NVFP4", "750", "memory")}, "input ID exceptions")
    night = read("night", 51, "id")
    settings = read("settings", 51, "id")
    expected = {(f"N{i:02}",) for i in range(1, 53) if i != 11}
    require(night.keys() == settings.keys() == expected, "night IDs")
    tree = read("gqa-tree", 12, "id")
    shared = night.keys() & tree.keys()
    require(shared == {("N34",), ("N38",), ("N39",), ("N40",)}, "shared controls")
    for key in shared:
        for col, value in tree[key].items():
            require(night[key][col] == value, f"control {key}, {col}")


def compare():
    pairs = read("pairs", 18, "k task repeat")
    runs = read("repeat", 36, "k task repeat arm")
    gains = []
    faster = shorter = 0
    for k, task in product(("256", "512"), ("guide", "print", "scene")):
        keys = [(k, task, str(i)) for i in (1, 2, 3)]
        samples = {arm: [runs[key + (arm,)] for key in keys] for arm in "AB"}
        for key, a, b in zip(keys, samples["A"], samples["B"]):
            require(a["prompt"] == b["prompt"] == str(1024 * int(k)), f"prompt {key}")
            require(a["image"] == b["image"] == "1024", f"image {key}")
            p = pairs[key]
            length = min(int(a["generated"]), int(b["generated"]))
            require(length == int(p["compared"]), f"compared length {key}")
            require(0 <= int(p["common_prefix"]) <= int(p["equal_by_position"]) <= length,
                    f"token counts {key}")
            faster += float(b["decode_tps"]) > float(a["decode_tps"])
            shorter += float(b["wall_s"]) < float(a["wall_s"])
        speeds = [tuple(median(float(r[c]) for r in samples[arm])
                        for c in ("prefill_tps", "decode_tps")) for arm in "AB"]
        (pa, da), (pb, db) = speeds
        gains.append(100 * (db / da - 1))
        print(f"{k}K {task:5}  A {pa:.0f}/{da:.1f}  B {pb:.0f}/{db:.1f}  {gains[-1]:+.1f}%")
    print(f"Median gain {median(gains):+.1f}%, B wins: decode {faster}/18, wall {shorter}/18")
    exact = sum(r["exact_ids"] == "True" for r in pairs.values())
    prefix = median(int(r["common_prefix"]) for r in pairs.values())
    print(f"Exact IDs {exact}/18, median common prefix {prefix:g}")
    for arm in "AB":
        rows = [r for r in runs.values() if r["arm"] == arm]
        auto = sum(int(r["auto_of_16"]) for r in rows)
        reviewed = sum(int(r["reviewed_of_16"]) for r in rows)
        print(f"{arm} auto {auto}/288, reviewed {reviewed}/288")


if __name__ == "__main__":
    check_archive()
    compare()
