"""Fixed one-stream benchmark. Called only by run.py."""
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
PROFILES = {256: (2452619264, 96), 512: (3935305728, 160)}


def config(k, arm):
    kv, extra = PROFILES[k]
    return dict(
        Q4_INPUT_K=str(k), BATCH_TOKENS="4096", Q4_CACHE_ARM="dynamic",
        Q4_STATIC_AUDIT="1", Q4_VISION_UVA="1", Q4_SELECTOR_TP2="1", Q4_WINDOW_ROPE="1",
        KV_BYTES=str(kv), HYBRID_ROWS=str(extra),
        HYBRID_COOP=str(int(arm == "B")), HYBRID_TREE=str(int(arm == "B")),
        HYBRID_AFFINITY=str(int(bool(os.getenv("Q4_TP_CORES")))),
        HYBRID_BATCH="4096", HYBRID_FUSED="1", HYBRID_BOOKS="1", HYBRID_CLOCK="1",
        HYBRID_PREPOOL="1", HYBRID_WMMA="1", HYBRID_STREAM="decode",
        HYBRID_LOGITS_MB="64", HYBRID_VOCAB="98304", HYBRID_ARGMAX="1",
        HYBRID_TUNED="1", HYBRID_SPARE="1", HYBRID_CHECK_CACHE="1",
        HYBRID_PRECOUNTS="1", HYBRID_ROPE="both", HYBRID_BORROW="1",
        HYBRID_PAGED8="wm_1_0", HYBRID_EXTRA="0", HYBRID_HANDOFF="1", HYBRID_EMBED="1",
    )


def launch(args, out, port, key):
    cfg = config(args.context, args.arm)
    (out / "env.json").write_text(json.dumps(cfg, indent=2))
    env = {k: v for k, v in os.environ.items() if not k.startswith(("HYBRID_", "ART_", "Q4_"))}
    if os.getenv("Q4_TP_CORES"):
        env["Q4_TP_CORES"] = os.environ["Q4_TP_CORES"]
    env.update(cfg)
    env.update(
        ART_RUN=str(out), VLLM_ENGINE_READY_TIMEOUT_S="2400",
        VLLM_SM75_PREFER_HUMMING="1", VLLM_QWEN4_SM75_TUNING="1",
        VLLM_QWEN4_SM75_GDN_WARPS="2", VLLM_QWEN4_SM75_FUSED_FRAGMENTS="1",
        VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC="1", VLLM_SM75_QSA_INDEXER_CUBLAS="1",
        VLLM_SM75_QSA_ATTN_CUDA="1", VLLM_SM75_QSA_GRAPH_VERIFY="1",
        WEICJ_SM75_TP_GREEDY_VERIFY="1", VLLM_KV_CACHE_LAYOUT="BLNHC",
        VLLM_SPARSE_INDEXER_MAX_LOGITS_MB="64", VLLM_USE_FLASHINFER_SAMPLER="0",
        VLLM_PLUGINS="lora_filesystem_resolver,lora_hf_hub_resolver",
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True,large_segment_size_mb:12",
        HF_HUB_OFFLINE="1", OMP_NUM_THREADS="8", OPENBLAS_NUM_THREADS="1",
        CUDA_DEVICE_ORDER="PCI_BUS_ID", TORCH_CUDA_ARCH_LIST="7.5", MAX_JOBS="2",
        VLLM_NO_USAGE_STATS="1", VLLM_API_KEY=key,
    )
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [
        str(ROOT / ".build/site"), str(ROOT / "rev2"), str(ROOT), env.get("PYTHONPATH")
    ]))
    spec = dict(method="dflash", num_speculative_tokens=7, model=str(args.draft),
                attention_backend="TRITON_ATTN", kv_cache_dtype="float16",
                draft_sample_method="greedy", enable_adaptive_verification=False)
    cmd = [
        sys.executable, "-m", "vllm.entrypoints.cli.main", "serve", str(args.target),
        "--host", "127.0.0.1", "--port", str(port), "--served-model-name", "q4-fp8",
        "--dtype", "half", "--tensor-parallel-size", "2", "--pipeline-parallel-size", "1",
        "--generation-config", "auto", "--gpu-memory-utilization", "0.96",
        "--max-model-len", str(args.context * 1024 + 65536), "--enable-chunked-prefill",
        "--max-num-seqs", "1", "--max-num-batched-tokens", cfg["BATCH_TOKENS"],
        "--trust-remote-code", "--enable-hc-sp", "--kv-cache-memory-bytes", cfg["KV_BYTES"],
        "--kernel-config.enable_jit_warmup=false",
        "--engram-config", '{"cpu_offload":true,"disk_offload":false}',
        "--no-enable-extensible-kv-cache", "--quantization", "fp8", "--kv-cache-dtype", "fp8",
        "--mamba-cache-mode", "align", "--no-enable-prefix-caching", "--mm-processor-cache-gb", "0",
        "--enable-prompt-tokens-details", "--reasoning-parser", "qwen4",
        "--limit-mm-per-prompt", '{"image":1,"video":0,"audio":0}',
        "--mm-processor-kwargs", '{"size":{"shortest_edge":65536,"longest_edge":1048576}}',
        "--additional-config",
        '{"gdn_prefill_backend":"flashqla_legacy","q4_selector_tp2":true,"q4_window_rope":true}',
        "--speculative-config", json.dumps(spec), "--per-request-spec-decode-metrics", "detailed",
        "--offload-backend", "uva", "--cpu-offload-gb", "16", "--cpu-offload-params",
        "visual", "w13_weight", "w2_weight",
        "--compilation-config", '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}',
    ]
    return cmd, env
