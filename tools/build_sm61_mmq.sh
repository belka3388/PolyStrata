#!/usr/bin/env bash
set -euo pipefail

# Build strata-poly with MMQ/DP4A enabled for Pascal sm_61 (GTX 1060 / Tesla P40).
# Requires CUDA 12.x (CUDA 13 dropped sm_61).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

CUDA_ARCH="${CUDA_ARCH:-61}"
BUILD_DIR="${BUILD_DIR:-/tmp/poly-build-mmq}"
JOBS="${JOBS:-$(nproc)}"
INSTALL_DIR="${INSTALL_DIR:-$REPO_ROOT/terminal/engine-poly}"
INSTALL_BIN=0
CLEAN=0

if [[ -z "${NVCC:-}" ]]; then
  for cand in /usr/local/cuda-12.9/bin/nvcc /usr/local/cuda-12.8/bin/nvcc /usr/local/cuda-12/bin/nvcc "$(command -v nvcc 2>/dev/null || true)"; do
    if [[ -n "$cand" && -x "$cand" ]]; then
      NVCC="$cand"
      break
    fi
  done
fi

usage() {
  cat <<'EOF'
Usage: tools/build_sm61_mmq.sh [options]

Options:
  --install        Back up existing terminal/engine-poly/strata-poly (.orig)
                   and install the newly built binary + update BUILD.json
  --clean          Remove BUILD_DIR before configuring
  --arch <sm>      CUDA architecture list (default: 61)
  --build-dir <d>  CMake build directory (default: /tmp/poly-build-mmq)
  --nvcc <path>    Path to CUDA 12.x nvcc
  -j, --jobs <n>   Parallel build jobs (default: nproc)
  -h, --help       Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --install) INSTALL_BIN=1; shift ;;
    --clean) CLEAN=1; shift ;;
    --arch) CUDA_ARCH="$2"; shift 2 ;;
    --build-dir) BUILD_DIR="$2"; shift 2 ;;
    --nvcc) NVCC="$2"; shift 2 ;;
    -j|--jobs) JOBS="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage; exit 2 ;;
  esac
done

if [[ -z "${NVCC:-}" || ! -x "$NVCC" ]]; then
  echo "Error: nvcc not found. Install CUDA 12.x (e.g. 12.9) or pass --nvcc /path/to/nvcc" >&2
  exit 1
fi

if [[ ! -d "$REPO_ROOT/engine/third_party/strata-llama" ]]; then
  echo "Error: missing $REPO_ROOT/engine/third_party/strata-llama" >&2
  exit 1
fi

echo "==> Repo:      $REPO_ROOT"
echo "==> NVCC:      $NVCC ($("$NVCC" --version | tail -n 1))"
echo "==> Arch:      sm_$CUDA_ARCH"
echo "==> Build dir: $BUILD_DIR"

if [[ "$CLEAN" -eq 1 ]]; then
  rm -rf "$BUILD_DIR"
fi

cmake -S "$REPO_ROOT/engine" -B "$BUILD_DIR" \
  -DSTRATA_POLY_MMQ=ON \
  -DSTRATA_GGML_DIR="$REPO_ROOT/engine/third_party/strata-llama" \
  -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" \
  -DCMAKE_CUDA_COMPILER="$NVCC"

cmake --build "$BUILD_DIR" --target strata-poly -j"$JOBS"

OUT_BIN="$BUILD_DIR/strata-poly"
if [[ ! -x "$OUT_BIN" ]]; then
  echo "Error: build succeeded but $OUT_BIN not found" >&2
  exit 1
fi

echo "==> Built: $OUT_BIN ($(du -h "$OUT_BIN" | cut -f1))"

if [[ "$INSTALL_BIN" -eq 1 ]]; then
  mkdir -p "$INSTALL_DIR"
  if [[ -f "$INSTALL_DIR/strata-poly" && ! -f "$INSTALL_DIR/strata-poly.orig" ]]; then
    cp -a "$INSTALL_DIR/strata-poly" "$INSTALL_DIR/strata-poly.orig"
    echo "==> Backed up previous binary to $INSTALL_DIR/strata-poly.orig"
  fi
  cp "$OUT_BIN" "$INSTALL_DIR/strata-poly"
  chmod +x "$INSTALL_DIR/strata-poly"

  CUDA_BIN_DIR="$(cd "$(dirname "$NVCC")" && pwd)"
  CUDA_LIB_DIR="$(cd "$(dirname "$NVCC")/../lib64" 2>/dev/null && pwd || echo "/usr/local/cuda-12.9/lib64")"
  SRC_REV="$(git -C "$REPO_ROOT" rev-parse --short=16 HEAD 2>/dev/null || echo "local")"

  cat > "$INSTALL_DIR/BUILD.json" <<EOF
{
 "source": "local",
 "version": "0.1.66",
 "archs": [
  $CUDA_ARCH
 ],
 "cuda_dirs": [
  "$CUDA_BIN_DIR",
  "$CUDA_LIB_DIR"
 ],
 "toolkit": 12,
 "src": "$SRC_REV",
 "vision": "none",
 "vision_src": null
}
EOF
  echo "==> Installed to $INSTALL_DIR/strata-poly"
else
  echo
  echo "To install manually:"
  echo "  cp -n \"$INSTALL_DIR/strata-poly\" \"$INSTALL_DIR/strata-poly.orig\""
  echo "  cp \"$OUT_BIN\" \"$INSTALL_DIR/strata-poly\""
  echo "Or re-run with: $0 --install"
fi
