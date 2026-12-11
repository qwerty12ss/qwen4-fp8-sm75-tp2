"""Run one isolated vLLM model and measure exactly aligned cold requests."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import signal
import socket
import subprocess
import tempfile
import time

import requests
from inputs import prepare, digest
from launch import ROOT, PROFILES, launch


def metrics(session, base):
    res = session.get(base + "/metrics", timeout=20)
    res.raise_for_status()
    values = {}
    pattern = r"(?m)^vllm:(\w+)(?:\{[^\n]*?\})? ([^\s]+)"
    for k, v in re.findall(pattern, res.text):
        values[k] = values.get(k, 0.) + float(v)
    return values


def measure(session, base, messages, expected, k, out, tag):
    req = dict(model="q4-fp8", messages=messages, temperature=0, top_p=1, seed=7,
               stream=True, stream_options={"include_usage": True}, reasoning_effort="high",
               chat_template_kwargs={"enable_thinking": True}, return_token_ids=True)
    body = json.dumps(req, ensure_ascii=False, separators=(",", ":")).encode()
    (out / "current").write_text(tag)
    before = metrics(session, base)
    answer, tokens = [], []
    start = time.monotonic()
    usage = finish = actual = first = None
    with session.post(base + "/v1/chat/completions", data=body,
                      headers={"Content-Type": "application/json"}, stream=True,
                      timeout=(15, None)) as res:
        res.raise_for_status()
        for line in res.iter_lines(chunk_size=65536):
            if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
                continue
            row = json.loads(line[5:])
            if row.get("error"):
                raise RuntimeError(row["error"])
            if row.get("usage"):
                usage = row["usage"]
            if ids := row.get("prompt_token_ids"):
                actual = digest(ids)
            for choice in row.get("choices", []):
                if ids := choice.get("token_ids"):
                    if first is None:
                        first = time.monotonic() - start
                    tokens.extend(ids)
                answer.append((choice.get("delta") or {}).get("content") or "")
                finish = choice.get("finish_reason") or finish
    wall = time.monotonic() - start
    delta = {k: v - before.get(k, 0.) for k, v in metrics(session, base).items()}
    if any(delta.get(f"request_{phase}_time_seconds_count") != 1 for phase in ["prefill", "decode"]):
        raise RuntimeError("Expected one isolated request in /metrics")
    pp, dt = (delta[f"request_{phase}_time_seconds_sum"] for phase in ["prefill", "decode"])
    offered = delta["spec_decode_num_draft_tokens_total"]
    accepted = delta["spec_decode_num_accepted_tokens_total"]
    n = usage["prompt_tokens"]
    details = usage["prompt_tokens_details"]
    image = details["multimodal_tokens"]["image"]
    if actual != expected or n != k * 1024 or image != 1024:
        raise RuntimeError(f"Prompt mismatch, {n} total, {image} image tokens")
    if details["cached_tokens"] or delta.get("num_preemptions_total") or delta.get("prefix_cache_hits_total"):
        raise RuntimeError("Preemption or prefix hit")
    text = "".join(answer)
    (out / f"{tag}.txt").write_text(text)
    if finish != "stop" or not text.strip() or len(tokens) != usage["completion_tokens"] or offered <= 0:
        raise RuntimeError(f"Incomplete generation, finish={finish}, tokens={len(tokens)}, draft={offered}")
    return dict(prompt=n, image=image, generated=len(tokens), finish=finish,
                request_sha256=hashlib.sha256(body).hexdigest(), output_ids_sha256=digest(tokens),
                prefill_tps=n/pp, decode_tps=(len(tokens)-1)/dt, ttft_s=first, wall_s=wall,
                acceptance_pct=100*accepted/offered)


def audit(out, tag, proc, args):
    paths = [out / f"{tag}.tp{rank}.json" for rank in range(2)]
    for _ in range(1800):
        if all(p.exists() for p in paths):
            break
        if proc.poll() is not None:
            raise RuntimeError("Worker exited during audit")
        time.sleep(.1)
    else:
        raise TimeoutError("Missing TP reports")
    a, b = [json.loads(p.read_text()) for p in paths]
    if a["cache"]["counters"] != b["cache"]["counters"]:
        raise RuntimeError("TP cache counters differ")
    for report in [a, b]:
        assert report["windows"] == report["graph"] > 0
        assert report["hot"]["errors"] == 0 and report["head"]["restored"]
        assert not any(report["cache"]["slot_and_plane_errors"])
        ref = report["last_window_reference"]
        assert len(ref) == 40 and all(x["finite"] and x["same_ids"] and x["different"] == 0 for x in ref)
        if args.arm == "B":
            assert len(report["coop"]["layers"]) == 10
            assert report["wide"]["disagreement"] == 0 and report["wide"]["branched"] > 0
    hits, misses = map(sum, zip(*a["cache"]["counters"]))
    return dict(decode_slots=a["cache"]["slots"], prefill_slots=a["hot"]["slots"],
                hit_pct=100*hits/(hits+misses), graph_windows=a["graph"],
                side_tokens=a.get("wide", {}).get("side", 0))


def main():
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("target", "draft", "image", "corpus", "task"):
        p.add_argument("--" + field, required=True, type=lambda s: Path(s).resolve(strict=True))
    p.add_argument("--arm", choices=["A", "B"], default="B")
    p.add_argument("--context", type=int, choices=PROFILES, required=True)
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--prepare-only", action="store_true")
    args = p.parse_args()
    if args.repeat < 1:
        p.error("repeat must be positive")
    os.umask(0o077)
    messages, expected = prepare(args)
    print("Input prepared", args.context * 1024, "tokens including 1024 image tokens", flush=True)
    if args.prepare_only:
        return
    if not (ROOT / "runtime").is_file() or (ROOT / "runtime").read_text().strip() != str(ROOT / ".build"):
        p.error("Run build.sh from this checkout first")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    key = secrets.token_hex(24)
    runs = ROOT / "runs"
    runs.mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix=f"{args.arm}{args.context}-", dir=runs))
    print("Local results", out, flush=True)
    cmd, env = launch(args, out, port, key)
    base = f"http://127.0.0.1:{port}"
    with requests.Session() as session, (out / "engine.log").open("w") as log:
        session.trust_env = False
        session.headers["Authorization"] = "Bearer " + key
        proc = subprocess.Popen(cmd, cwd=ROOT / "rev2", env=env, start_new_session=True,
                                stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 2800
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError("Engine exited. Inspect engine.log")
                try:
                    if session.get(base + "/v1/models", timeout=5).ok:
                        break
                except requests.RequestException:
                    pass
                time.sleep(2)
            else:
                raise TimeoutError("Engine startup")
            print("Ready", flush=True)
            for i in range(args.repeat):
                tag = f"run{i+1}"
                result = measure(session, base, messages, expected, args.context, out, tag)
                result.update(audit(out, tag, proc, args), arm=args.arm)
                (out / f"{tag}.json").write_text(json.dumps(result, indent=2) + "\n")
                print(json.dumps(result, indent=2), flush=True)
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()


if __name__ == "__main__":
    main()
