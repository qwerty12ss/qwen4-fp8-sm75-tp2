#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
umask 077
python3 prepare.py "$@"
python3 verify.py
out="$PWD/.build"
base="$out/seppia"
(cd "$base" && sha256sum -c "$OLDPWD/seppia.sha256")
nvcc=${NVCC:-${CUDA_HOME:-/usr/local/cuda}/bin/nvcc}
compile() {
    local name=$1
    shift
    echo "Building $name"
    "$nvcc" -std=c++20 -arch=sm_75 -O3 -Xcompiler -fPIC --shared --cudart=shared \
        "$@" -o "$out/lib$name.new.so"
    mv "$out/lib$name.new.so" "$out/lib$name.so"
}
compile stage -I"$base/include" -I"$base/src" "$base/src/kernels/moe/cache.cu" bridge.cu
compile precache precache75.cu
compile prefill prefill_sm75.cu
compile paged index_sm75.cu
compile transfer transfer.cu
compile coop75 coop75.cu
compile tree75 tree75.cu
printf '%s\n' "$out" >runtime
echo "Built SM75 FP8 TP2"
