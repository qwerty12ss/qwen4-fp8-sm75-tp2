#!/usr/bin/env bash
# Build in a pinned image, run offline. No host Python packages are needed.
set -euo pipefail
cd -- "$(dirname -- "$0")"
image=ghcr.io/weicj/vllm-2080ti-definitive@sha256:661e9b1ac745c46ed86b26cc7c962c83a481a348f6e4b0fe41295b08d7664fda
args=(--rm --init --user "$(id -u):$(id -g)" -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1
      -v "$PWD:/recipe" -w /recipe --entrypoint /bin/bash)
case "${1:-}" in
  build)
    exec docker run "${args[@]}" "$image" ./build.sh
    ;;
  test|run)
    mode=$1
    shift
    args+=(--gpus "\"device=${GPUS:-0,1}\"" --network none --shm-size=64g --ulimit memlock=-1:-1)
    if [[ -n ${Q4_TP_CORES:-} ]]; then
        args+=(-e "Q4_TP_CORES=$Q4_TP_CORES")
    fi
    if [[ "$mode" == test ]]; then
        exec docker run "${args[@]}" "$image" -ec 'for t in tree_unit.py paths_unit.py qsa_unit.py; do python3 "$t"; done'
    fi
    args+=(-v "${MODELS:-$PWD/models}:/models:ro" -v "${INPUTS:-$PWD/inputs}:/inputs:ro")
    exec docker run "${args[@]}" "$image" -ec 'exec python3 run.py --target /models/target --draft /models/draft --image /inputs/image.png --corpus /inputs/corpus.txt --task /inputs/task.txt "$@"' bash "$@"
    ;;
  *)
    echo "Usage: ./container.sh build | test | run --context 256|512 --arm A|B [--repeat N]" >&2
    exit 2
    ;;
esac
