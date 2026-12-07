#!/usr/bin/env bash
# Usage: ./build.sh ENV [--debug] [--fp32] [extra compiler flags...]
#        ./build.sh --all [--debug] [--fp32] [extra compiler flags...]
# Incrementally compiles src/ object files into build/obj/ and builds the
# environment plugin build/envs/ENV.so + ./roe. Uses hipcc on ROCm, nvcc on CUDA.
set -euo pipefail
cd "$(dirname "$0")"
usage() {
    local envs=()
    for d in envs/*/; do
        local e=$(basename "$d")
        [[ -f envs/$e/$e.h ]] && envs+=("$e")
    done
    cat <<EOF
Usage: ./build.sh ENV|--all [--debug] [--fp32] [extra flags...] | ./build.sh --help
Options: --all (all envs), --debug (-O0 -g), --fp32 (fp32 Type; default: bf16), --help/-h
Env vars: GPU_ARCH (default: native), RAYLIB_DIR, ROCM_PATH
Environments: ${envs[*]:-(none)}
EOF
}
opt="-O3"
tag="rel"
target=""
extra=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --help|-h) usage; exit 0 ;;
        --debug) opt="-O0 -g"; tag="dbg"; shift ;;
        --fp32)  extra+=(-DROE_FP32); shift ;;
        --all)
            if [[ -z $target ]]; then target="--all"; else extra+=("$1"); fi
            shift ;;
        *)
            if [[ -z $target && $1 != -* ]]; then target="$1"; else extra+=("$1"); fi
            shift ;;
    esac
done
if [[ -z $target ]]; then
    usage >&2
    exit 1
fi
extra_tag=$(printf '%s' "${extra[*]:-}" | cksum | awk '{print $1}')
objdir="build/obj/${tag}_${extra_tag}"
mkdir -p "$objdir" build/envs

raylib_defs=()
raylib_inc=()
raylib_libs=()
if [[ -n ${RAYLIB_DIR:-} ]]; then
    raylib_defs+=(-DROE_RAYLIB)
    raylib_inc+=(-I"$RAYLIB_DIR/include")
    raylib_libs+=(-L"$RAYLIB_DIR/lib" -Wl,-rpath,"$RAYLIB_DIR/lib" -lraylib)
elif command -v pkg-config >/dev/null 2>&1 && pkg-config --exists raylib; then
    raylib_defs+=(-DROE_RAYLIB)
    read -ra raylib_inc <<< "$(pkg-config --cflags raylib)"
    read -ra raylib_libs <<< "$(pkg-config --libs raylib)"
    pc_libdir=$(pkg-config --variable=libdir raylib 2>/dev/null || true)
    if [[ -n $pc_libdir && $pc_libdir != /usr/lib && $pc_libdir != /usr/lib64 && $pc_libdir != /lib ]]; then
        raylib_libs+=(-Wl,-rpath,"$pc_libdir")
    fi
else
    for d in /usr/local /usr /opt/homebrew "$HOME/.local" "${CONDA_PREFIX:-}"; do
        if [[ -n $d && -f "$d/include/raylib.h" ]]; then
            raylib_defs+=(-DROE_RAYLIB)
            if [[ $d != /usr ]]; then
                raylib_inc+=(-I"$d/include")
                raylib_libs+=(-L"$d/lib" -Wl,-rpath,"$d/lib")
            fi
            raylib_libs+=(-lraylib)
            break
        fi
    done
fi
raylib_stamp="build/envs/.raylib_flags"
raylib_flags="${raylib_defs[*]:-}|${raylib_inc[*]:-}|${raylib_libs[*]:-}"
if [[ ! -f $raylib_stamp ]] || [[ $(cat "$raylib_stamp") != "$raylib_flags" ]]; then
    printf '%s\n' "$raylib_flags" > "$raylib_stamp"
fi

if command -v hipcc >/dev/null 2>&1; then
    backend=hip
    rocm=${ROCM_PATH:-/opt/rocm}
    gpu_cc=(hipcc --offload-arch="${GPU_ARCH:-native}" -std=c++17 $opt -march=native -Wno-unused-result -Wno-unused-value -Isrc -x hip)
    gpu_link=(hipcc --offload-arch="${GPU_ARCH:-native}" -L"$rocm/lib" -Wl,-rpath,"$rocm/lib" -lhipblas -lhipblaslt -lhiprtc -lpthread -lm -ldl)
else
    backend=cuda
    gpu_cc=(nvcc -arch="${GPU_ARCH:-native}" -std=c++17 $opt -Xcompiler=-march=native -Isrc -x cu)
    gpu_link=(nvcc -arch="${GPU_ARCH:-native}" -lcublas -lcublasLt -lnvrtc -lcuda -lpthread -lm -ldl)
fi
host_cc=(g++ -std=c++17 $opt -march=native -Wno-unused-result -Wno-unused-value -Isrc)

needs_build() {
    local out=$1; shift
    [[ ! -f $out ]] && return 0
    for dep in "$@"; do
        [[ $dep -nt $out ]] && return 0
    done
    return 1
}

build_env_plugin() {
    local env=$1
    local hdr="envs/$env/$env.h"
    [[ -f $hdr ]] || { echo "missing $hdr" >&2; exit 1; }
    local out="build/envs/$env.so"
    if needs_build "$out" "$raylib_stamp" src/env_plugin.cpp src/env.h src/config.h envs/"$env"/*; then
        "${host_cc[@]}" -shared -fPIC -I. "${raylib_inc[@]}" "${raylib_defs[@]}" \
            -DENV_HEADER="\"$hdr\"" -DENV_NAME="\"$env\"" \
            src/env_plugin.cpp "${raylib_libs[@]}" -lm -o "$out.tmp"
        mv "$out.tmp" "$out"
    fi
}

# Build core object files incrementally (in parallel when dirty)
pids=()
compile_bg() {
    local out=$1; shift
    ("$@" -o "$out.tmp" && mv "$out.tmp" "$out") &
    pids+=($!)
}
build_host() { local out=$1; shift; needs_build "$out" "$@" && compile_bg "$out" "${host_cc[@]}" "${extra[@]}" -c "$1" || true; }
build_gpu()  { local out=$1; shift; needs_build "$out" "$@" && compile_bg "$out" "${gpu_cc[@]}"  "${extra[@]}" -c "$1" || true; }

build_host "$objdir/ad_host.o" src/ad/ad_host.cpp src/ad/api.h src/ad/lib.h src/ad/ir.h src/ad/params.h src/ad/autodiff.h src/ad/host.h
build_gpu "$objdir/gemm.o" src/gemm.cu src/gemm.cuh src/wmma.cuh src/gpu.h src/cache.h
build_gpu "$objdir/optim.o" src/optim.cu src/nn.cuh src/normuon.cuh src/gemm.cuh src/gpu.h src/cache.h

ad_compile_objs=()
if [[ -f src/ad/ad_compile.cpp ]]; then
    build_host "$objdir/ad_compile.o" src/ad/ad_compile.cpp src/ad/compile.h src/ad/codegen.h src/ad/autodiff.h src/ad/ir.h src/ad/params.h src/ad/api.h
    ad_compile_objs=("$objdir/ad_compile.o")
    build_gpu "$objdir/ad_gpu.o" src/ad/ad_gpu.cu src/ad/program.h src/ad/launch.h src/ad/jit.h src/ad/ir.h src/ad/params.h src/ad/api.h src/gemm.cuh src/gpu.h src/cache.h
else
    build_gpu "$objdir/ad_gpu.o" src/ad/ad_gpu.cu src/ad/program.h src/ad/launch.h src/ad/jit.h src/ad/codegen.h src/ad/compile.h src/ad/autodiff.h src/ad/ir.h src/ad/params.h src/ad/api.h src/gemm.cuh src/gpu.h src/cache.h
fi

build_gpu "$objdir/pqn_kernels.o" src/pqn/kernels.cu src/pqn/kernels.cuh src/pqn/model.h src/ad/api.h src/ad/lib.h src/ad/conv.h src/ad/program.h src/nn.cuh src/normuon.cuh src/gemm.cuh src/gpu.h src/config.h

codec_objs=()
balatro_codec_deps=(src/codecs/balatro.cu src/codecs/balatro.h src/codecs/registry.h src/pqn/model.h src/pqn/kernels.cuh src/ad/api.h src/ad/lib.h src/ad/params.h src/ad/program.h src/nn.cuh src/gpu.h envs/balatro/balatro_abi.h envs/balatro/balatro_core.h envs/balatro/joker_signatures.h envs/balatro/consumable_signatures.h)
if [[ $target == balatro || $target == --all ]]; then
    build_gpu "$objdir/codec_balatro.o" "${balatro_codec_deps[@]}"
    codec_objs+=("$objdir/codec_balatro.o")
elif [[ -f "$objdir/codec_balatro.o" ]] && ! needs_build "$objdir/codec_balatro.o" "${balatro_codec_deps[@]}"; then
    codec_objs+=("$objdir/codec_balatro.o")
fi

build_gpu "$objdir/runner.o" src/runner.cu src/runner.h src/codecs/registry.h src/pqn/model.h src/pqn/kernels.cuh src/ad/api.h src/ad/lib.h src/ad/conv.h src/ad/program.h src/nn.cuh src/normuon.cuh src/gemm.cuh src/gpu.h src/env.h src/vec.h src/park.h src/config.h
build_gpu "$objdir/ckpt.o" src/ckpt.cpp src/ckpt.h src/runner.h src/pqn/model.h src/pqn/kernels.cuh src/ad/api.h src/ad/program.h src/config.h src/env.h src/gpu.h
build_host "$objdir/ui.o" src/ui.cpp src/ui.h src/config.h src/env.h
build_gpu "$objdir/eval.o" src/eval.cu src/eval.h src/ui.h src/runner.h src/ckpt.h src/pqn/model.h src/pqn/kernels.cuh src/ad/api.h src/ad/program.h src/env.h src/vec.h src/config.h src/gpu.h
build_gpu "$objdir/trainer.o" src/trainer.cu src/trainer.h src/runner.h src/eval.h src/ckpt.h src/ui.h src/pqn/model.h src/pqn/kernels.cuh src/ad/api.h src/ad/program.h src/env.h src/vec.h src/park.h src/config.h src/gpu.h
build_gpu "$objdir/main.o" src/main.cpp src/cache.h src/ckpt.h src/config.h src/env.h src/eval.h src/trainer.h src/ui.h src/runner.h src/gpu.h

# Build env plugin(s) in parallel too
default_env=""
if [[ $target == --all ]]; then
    for d in envs/*/; do
        e=$(basename "$d")
        [[ -f envs/$e/$e.h ]] || continue
        [[ -z $default_env ]] && default_env="$e"
        build_env_plugin "$e" &
        pids+=($!)
    done
else
    default_env="$target"
    build_env_plugin "$target" &
    pids+=($!)
fi

for pid in "${pids[@]}"; do wait "$pid"; done

# Tiny default-env object so `./roe train` knows the built env while `--env=X` can switch freely
def_cpp="$objdir/default_env.cpp"
def_src="const char* roe_default_env = \"$default_env\";"
if [[ ! -f $def_cpp ]] || [[ ! -f $objdir/default_env.o ]] || [[ $(cat "$def_cpp") != "$def_src" ]]; then
    printf '%s\n' "$def_src" > "$def_cpp"
    "${host_cc[@]}" -c "$def_cpp" -o "$objdir/default_env.o"
fi

objs=("$objdir/ad_host.o" "${ad_compile_objs[@]}" "$objdir/gemm.o" "$objdir/optim.o" "$objdir/ad_gpu.o" "$objdir/pqn_kernels.o"
      "$objdir/runner.o" "$objdir/ckpt.o" "$objdir/ui.o" "$objdir/eval.o" "$objdir/trainer.o"
      "$objdir/main.o" "$objdir/default_env.o")
if (( ${#codec_objs[@]} > 0 )); then
    objs+=("${codec_objs[@]}")
fi
link_stamp="build/.link_objs"
link_key="${objs[*]}"
if [[ ! -f $link_stamp ]] || [[ $(cat "$link_stamp") != "$link_key" ]]; then
    printf '%s\n' "$link_key" > "$link_stamp"
fi
if needs_build roe "$link_stamp" "${objs[@]}"; then
    "${gpu_link[@]}" "${objs[@]}" -o roe.tmp
    mv roe.tmp roe
fi
echo "built ./roe ($default_env)"
