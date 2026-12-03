#!/usr/bin/env bash
# One entry point for the three deep baselines CFIN, CA-TFHN and MST-GCN (Linux server, conda):
#
#   bash scripts/baselines.sh            # = setup: envs, clones, missing features, checks, smoke tests
#   bash scripts/baselines.sh check      # checks only (nothing is installed or built)
#   bash scripts/baselines.sh run        # checks, then the 9 runs in the background (run_baselines_rerun.sh)
#   bash scripts/baselines.sh progress   # progress of the last run: seed, epoch, val AUC, best epoch, test AUC
#   bash scripts/baselines.sh watch [60] # the same, refreshed every 60 s (Ctrl-C leaves, the runs go on)
#   bash scripts/baselines.sh stop       # stop the last run (driver and every python under it)
#
# Every run trains the authors' number of epochs (CFIN 27, CA-TFHN 15 or 103 on OULAD, MST-GCN 8) and
# scores the checkpoint of the best validation AUC (best_epoch in results.csv), as M.
#
# Settings (environment variables):
#   GPU=0                      GPU of setup, smoke and features (CUDA_VISIBLE_DEVICES)
#   GPUS="0 1"                 GPUs of "run", given to the 9 runs in turn (default: GPU)
#   VARIANTS="x59 orig"        which variants setup prepares (orig = the authors' full inputs, XuetangX)
#   SEEDS="1 11 111 1111 11111"
#   REINSTALL="cfin graph"     rebuild these conda envs from scratch (names: cfin catfhn graph)
#   SMOKE=0                    skip the smoke tests (1 short epoch of each model on XuetangX X59)
#   FEATURES=0                 do not build missing features (only report them)
#   CFIN_TF=auto|tf|nvidia     TensorFlow of CFIN: tf = tensorflow 1.15.5 + CUDA 10.0 (GPUs before
#                              Ampere), nvidia = nvidia-tensorflow 1.15 (Ampere and newer); auto picks
#                              from the compute capability of the GPU
# Logs of setup / check: outputs/logs/setup_<stamp>/.

set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
MODE="${1:-setup}"

SEEDS="${SEEDS:-1 11 111 1111 11111}"
VARIANTS="${VARIANTS:-x59 orig}"
REINSTALL="${REINSTALL:-}"
SMOKE="${SMOKE:-1}"
FEATURES="${FEATURES:-1}"
CFIN_TF="${CFIN_TF:-auto}"
GPU="${GPU:-0}"
export CUDA_VISIBLE_DEVICES="$GPU"
export PYTHONNOUSERSITE=1                           # ~/.local packages never leak into the envs

PASS=0; WARN=0; FAIL=0
ok()   { PASS=$((PASS + 1)); printf '  \033[32m[OK]\033[0m   %s\n' "$*"; }
warn() { WARN=$((WARN + 1)); printf '  \033[33m[WARN]\033[0m %s\n' "$*"; }
bad()  { FAIL=$((FAIL + 1)); printf '  \033[31m[FAIL]\033[0m %s\n' "$*"; }
title() { printf '\n\033[1m== %s\033[0m\n' "$*"; }
has_variant() { [[ " $VARIANTS " == *" $1 "* ]]; }

last_rerun() { ls -dt "$ROOT"/outputs/logs/rerun_* 2>/dev/null | head -1; }
driver_alive() {
    local dir; dir="$(last_rerun)"
    [[ -n "$dir" && -f "$dir/driver.pid" ]] && kill -0 "$(cat "$dir/driver.pid")" 2>/dev/null
}

# ---------------------------------------------------------------------------------------------------
# progress / watch / stop need no conda
case "$MODE" in
progress|watch)
    PYTHON="$(command -v python3 || command -v python)"
    [[ "$MODE" == "watch" ]] && exec "$PYTHON" "$ROOT/scripts/baselines_progress.py" --watch "${2:-60}" "${@:3}"
    exec "$PYTHON" "$ROOT/scripts/baselines_progress.py" "${@:2}"
    ;;
stop)
    dir="$(last_rerun)"
    if driver_alive; then
        pid="$(cat "$dir/driver.pid")"
        kill -- "-$pid" 2>/dev/null && echo "Stopped the run of $dir (process group $pid)."
        sleep 3
        # leftovers outside the process group: CFIN main.py, CA-TFHN train.py, MST-GCN main.py
        pkill -f "main.py --seed .* --x-dir|train.py -r .* -indir|main.py --dataset xuetangx --raw_dir" 2>/dev/null || true
        command -v nvidia-smi >/dev/null && nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
    else
        echo "No run is going (last: ${dir:-none})."
    fi
    exit 0
    ;;
setup|check|run) ;;
*)  sed -n '2,25p' "$0"; exit 1 ;;
esac

STAMP="$(date +%d-%m-%Y_%H-%M-%S)"
SLOG="$ROOT/outputs/logs/setup_$STAMP"
mkdir -p "$SLOG"
exec > >(tee -a "$SLOG/$MODE.log") 2>&1
echo "baselines.sh $MODE  ($(date '+%F %T'), log $SLOG/$MODE.log)"

# ---------------------------------------------------------------------------------------------------
title "1. System"
command -v git >/dev/null && ok "git $(git --version | awk '{print $3}')" || bad "git missing"
command -v curl >/dev/null || command -v wget >/dev/null && ok "curl/wget present" || warn "neither curl nor wget (needed once for user_info.csv of VARIANT=orig)"
if ! command -v conda >/dev/null; then
    for c in "$HOME/miniconda3" "$HOME/anaconda3" "$HOME/miniforge3" /opt/conda; do
        [[ -x "$c/bin/conda" ]] && { export PATH="$c/bin:$PATH"; break; }
    done
fi
if command -v conda >/dev/null; then
    CONDA_BASE="$(conda info --base)"; ok "conda $(conda --version | awk '{print $2}') at $CONDA_BASE"
else
    bad "conda not found: install Miniconda (https://docs.conda.io/en/latest/miniconda.html) and rerun"
    exit 1
fi
HAS_GPU=0; CC_MAJOR=0
if command -v nvidia-smi >/dev/null && nvidia-smi -L >/dev/null 2>&1; then
    HAS_GPU=1
    driver="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)"
    while IFS= read -r line; do ok "GPU $line"; done < <(nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader)
    cc="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader -i "${GPU%%,*}" 2>/dev/null | head -1 | tr -d ' ')"
    [[ "$cc" =~ ^[0-9]+\.[0-9]+$ ]] && CC_MAJOR="${cc%%.*}"
    ok "NVIDIA driver $driver, GPU $GPU compute capability ${cc:-unknown}"
    major="${driver%%.*}"
    (( major >= 470 )) || warn "driver $driver is old: CUDA 11.3/11.6 wheels want driver >= 470"
else
    warn "no NVIDIA GPU visible (nvidia-smi): everything runs on CPU, slowly"
fi
free_gb="$(df -Pk "$ROOT" | awk 'NR==2{printf "%d", $4/1048576}')"
(( free_gb >= 20 )) && ok "disk: ${free_gb} GB free" || warn "disk: only ${free_gb} GB free (orig variants extract ~6 GB of raw logs, graph caches need more)"

if [[ "$CFIN_TF" == "auto" ]]; then
    if (( HAS_GPU && CC_MAJOR >= 8 )); then CFIN_TF=nvidia; else CFIN_TF=tf; fi
fi

# ---------------------------------------------------------------------------------------------------
# conda envs: name -> python; created when missing (or listed in REINSTALL), repaired when the check fails
env_py() { echo "$CONDA_BASE/envs/$1/bin/python"; }
PY_CFIN="$(env_py cfin)"; PY_CATFHN="$(env_py catfhn)"; PY_MSTGCN="$(env_py graph)"

if (( HAS_GPU )); then TORCH_CATFHN=cu113; TORCH_GRAPH=cu116; else TORCH_CATFHN=cpu; TORCH_GRAPH=cpu; fi

create_env() {   # name python-version [extra conda packages]
    local name="$1" pyver="$2"; shift 2
    if [[ -d "$CONDA_BASE/envs/$name" ]]; then conda env remove -y -n "$name" >/dev/null; fi
    echo "  creating env $name (python $pyver $*) ..."
    # conda-forge only: the defaults channel asks for terms-of-service acceptance on new conda
    conda create -y -q -n "$name" --override-channels -c conda-forge "python=$pyver" "$@" >>"$SLOG/conda_$name.log" 2>&1
}

pip_env() { local py="$1"; shift; "$py" -m pip install -q --no-input "$@" >>"$SLOG/pip_$(basename "$(dirname "$(dirname "$py")")").log" 2>&1; }

install_cfin() {
    if [[ "$CFIN_TF" == "nvidia" ]]; then
        create_env cfin 3.8 || return 1
        pip_env "$PY_CFIN" --upgrade pip
        # NVIDIA's TensorFlow 1.15 build with CUDA 12 for Ampere and newer (the CUDA libraries come as wheels)
        pip_env "$PY_CFIN" --extra-index-url https://pypi.ngc.nvidia.com nvidia-tensorflow || return 1
        pip_env "$PY_CFIN" pandas==1.1.5 scikit-learn==0.24.2 "protobuf==3.20.3" h5py
    else
        if (( HAS_GPU )); then
            # CUDA 10.0 + cuDNN 7.6 inside the env: the libraries tensorflow 1.15 is built against
            create_env cfin 3.7 cudatoolkit=10.0 cudnn=7.6 \
                || { warn "cudatoolkit 10.0 / cudnn 7.6 not installable: CFIN env without them (CPU)"; create_env cfin 3.7; } || return 1
        else
            create_env cfin 3.7 || return 1
        fi
        pip_env "$PY_CFIN" -r baseline/CFIN/requirements.txt
    fi
}
install_catfhn() {
    create_env catfhn 3.9 || return 1
    # requirements.txt pins the README versions with CPU wheels; same versions, CUDA 11.3 wheels on a GPU server
    sed -e "s#whl/cpu#whl/$TORCH_CATFHN#; s#torch-1.11.0+cpu#torch-1.11.0+$TORCH_CATFHN#; s#^torch==1.11.0\$#torch==1.11.0+$TORCH_CATFHN#" \
        baseline/CA-TFHN/requirements.txt > "$SLOG/req_catfhn.txt"
    pip_env "$PY_CATFHN" -r "$SLOG/req_catfhn.txt"
}
install_graph() {
    create_env graph 3.9 || return 1
    sed -e "s#whl/cu116#whl/$TORCH_GRAPH#" baseline/MST-GCN/requirements.txt > "$SLOG/req_graph.txt"
    pip_env "$PY_MSTGCN" -r "$SLOG/req_graph.txt" || return 1
    if (( HAS_GPU )); then
        pip_env "$PY_MSTGCN" "${DGL_SPEC:-dgl<2}" -f https://data.dgl.ai/wheels/cu116/repo.html || return 1
        # libdgl.so links the CUDA 11 runtime by its plain name (libcudart.so.11.0, ...), which the torch
        # wheel does not provide (its copies are renamed); these wheels do, run_mstgcn.sh puts them on LD_LIBRARY_PATH
        pip_env "$PY_MSTGCN" nvidia-cuda-runtime-cu11 nvidia-cublas-cu11 nvidia-cusparse-cu11 nvidia-curand-cu11
    else
        pip_env "$PY_MSTGCN" "${DGL_SPEC:-dgl<2}" -f https://data.dgl.ai/wheels/repo.html
    fi
}

# Import every package the code uses and run one small op on the GPU. Prints OK / WARN / FAIL lines.
check_py_cfin='
import os, sys
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
def say(k, m): print(k, m, flush=True)
say("OK", "python " + sys.version.split()[0])
try:
    import numpy, pandas, sklearn, h5py
    say("OK", "numpy %s, pandas %s, scikit-learn %s" % (numpy.__version__, pandas.__version__, sklearn.__version__))
except Exception as e:
    say("FAIL", "import: %r" % e)
try:
    import tensorflow as tf
    tf.compat.v1.logging.set_verbosity(tf.compat.v1.logging.ERROR)
    say("OK" if tf.__version__.startswith("1.15") else "FAIL", "tensorflow %s (CFIN needs 1.15)" % tf.__version__)
    if tf.test.is_gpu_available():
        with tf.device("/gpu:0"):
            c = tf.matmul(tf.ones((256, 256)), tf.ones((256, 256)))
        with tf.Session(config=tf.ConfigProto(allow_soft_placement=False)) as s:
            v = s.run(c)[0, 0]
        say("OK" if v == 256 else "FAIL", "tensorflow GPU matmul (%.0f, expected 256)" % v)
    else:
        say("WARN" if os.environ.get("WANT_GPU") == "1" else "OK", "tensorflow does not see the GPU: CFIN runs on CPU (slower, same results)")
except Exception as e:
    say("FAIL", "tensorflow: %r" % e)
'
check_py_catfhn='
import os, sys
def say(k, m): print(k, m, flush=True)
say("OK", "python " + sys.version.split()[0])
try:
    import numpy, pandas, sklearn, tqdm, torch, torch_scatter, torch_sparse, torch_cluster, torch_spline_conv, torch_geometric
    say("OK" if torch.__version__.startswith("1.11") else "WARN", "torch %s, torch-geometric %s, numpy %s, pandas %s, scikit-learn %s"
        % (torch.__version__, torch_geometric.__version__, numpy.__version__, pandas.__version__, sklearn.__version__))
    from torch_geometric.nn import SAGEConv
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cpu":
        say("FAIL" if os.environ.get("WANT_GPU") == "1" else "OK", "torch does not see the GPU (CUDA build %s)" % torch.version.cuda)
    x = torch.ones(3, 4, device=dev); ei = torch.tensor([[0, 1, 2], [1, 2, 0]], device=dev)
    y = SAGEConv(4, 2).to(dev)(x, ei)
    s = torch_scatter.scatter_add(torch.ones(4, device=dev), torch.tensor([0, 0, 1, 1], device=dev))
    good = tuple(y.shape) == (3, 2) and s.tolist() == [2.0, 2.0]
    say("OK" if good else "FAIL", "torch-geometric / torch-scatter forward on %s" % (torch.cuda.get_device_name(0) if dev == "cuda" else "CPU"))
except Exception as e:
    say("FAIL", "%r" % e)
'
check_py_graph='
import os, sys
def say(k, m): print(k, m, flush=True)
say("OK", "python " + sys.version.split()[0])
try:
    import dgl                       # first, as xuetangx_graph_builder.py: torch loaded first would hide a missing libcudart
    import matplotlib; matplotlib.use("Agg")
    import numpy, pandas, sklearn, scipy, seaborn, tqdm, openpyxl, torch
    say("OK", "torch %s, numpy %s, pandas %s, scikit-learn %s" % (torch.__version__, numpy.__version__, pandas.__version__, sklearn.__version__))
    import dgl, dgl.function as fn
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cpu":
        say("FAIL" if os.environ.get("WANT_GPU") == "1" else "OK", "torch does not see the GPU (CUDA build %s)" % torch.version.cuda)
    g = dgl.graph(([0, 1, 2], [1, 2, 0])).to(dev)
    g.ndata["h"] = torch.ones(3, 2, device=dev)
    g.update_all(fn.copy_u("h", "m"), fn.sum("m", "o"))
    good = g.ndata["o"].sum().item() == 6.0
    say("OK" if good else "FAIL", "dgl %s message passing on %s" % (dgl.__version__, torch.cuda.get_device_name(0) if dev == "cuda" else "CPU"))
    import pandas as pd
    if int(numpy.__version__.split(".")[0]) >= 2:
        say("FAIL", "numpy %s: torch 1.12 / dgl need numpy < 2" % numpy.__version__)
except Exception as e:
    say("FAIL", "%r" % e)
'

check_env() {   # name python check-code  -> 0 when no FAIL
    local name="$1" py="$2" code="$3" out k msg fails=0
    if [[ ! -x "$py" ]]; then bad "env $name missing ($py)"; return 1; fi
    local libs=""
    [[ "$name" == "cfin" && -d "$CONDA_BASE/envs/cfin/lib" ]] && libs="$CONDA_BASE/envs/cfin/lib"
    if [[ "$name" == "graph" ]]; then                  # the same CUDA libraries run_mstgcn.sh adds
        local d; for d in "$CONDA_BASE"/envs/graph/lib/python3*/site-packages/nvidia/*/lib; do
            if [[ -d "$d" ]]; then libs="$d${libs:+:$libs}"; fi
        done
        local libdgl; libdgl="$(ls "$CONDA_BASE"/envs/graph/lib/python3*/site-packages/dgl/libdgl.so 2>/dev/null | head -1)"
        if [[ -n "$libdgl" ]]; then
            local nf; nf="$(LD_LIBRARY_PATH="${libs:+$libs:}${LD_LIBRARY_PATH:-}" ldd "$libdgl" | awk '/not found/{print $1}' | tr '\n' ' ')"
            if [[ -n "$nf" ]]; then bad "graph: libdgl.so cannot find $nf"; return 1; fi
        fi
    fi
    out="$(LD_LIBRARY_PATH="${libs:+$libs:}${LD_LIBRARY_PATH:-}" WANT_GPU="$HAS_GPU" timeout 600 "$py" -c "$code" 2>>"$SLOG/check_$name.err")" \
        || { [[ -n "$out" ]] || out="FAIL python exited with an error, see $SLOG/check_$name.err"; }
    while read -r k msg; do
        case "$k" in
            OK) ok "$name: $msg" ;;
            WARN) warn "$name: $msg" ;;
            FAIL) bad "$name: $msg"; fails=1 ;;
        esac
    done <<< "$out"
    return "$fails"
}

title "2. Conda envs (cfin: python 3.7/3.8 + TF 1.15 [$CFIN_TF] | catfhn: python 3.9 + torch 1.11 $TORCH_CATFHN + PyG | graph: python 3.9 + torch 1.12.1 $TORCH_GRAPH + DGL)"
for spec in "cfin|$PY_CFIN|install_cfin|$check_py_cfin" "catfhn|$PY_CATFHN|install_catfhn|$check_py_catfhn" "graph|$PY_MSTGCN|install_graph|$check_py_graph"; do
    IFS='|' read -r name py installer code <<< "$spec"
    if [[ "$MODE" == "setup" ]]; then
        if [[ ! -x "$py" || " $REINSTALL " == *" $name "* ]]; then
            echo "  installing env $name (logs $SLOG/conda_$name.log, pip_$name.log; takes minutes) ..."
            "$installer" || { bad "env $name: installation failed, see $SLOG/conda_$name.log and pip_$name.log"; continue; }
        fi
        f0=$FAIL
        if ! check_env "$name" "$py" "$code" && [[ "$name" == "graph" ]] && (( HAS_GPU )); then
            echo "  env graph: adding the CUDA 11 runtime wheels that libdgl.so loads ..."
            FAIL=$f0
            pip_env "$PY_MSTGCN" nvidia-cuda-runtime-cu11 nvidia-cublas-cu11 nvidia-cusparse-cu11 nvidia-curand-cu11
            check_env "$name" "$py" "$code" && continue
        fi
        if (( FAIL > f0 )); then
            echo "  env $name has problems: repairing (fresh install) ..."
            FAIL=$f0
            "$installer" || { bad "env $name: repair failed, see $SLOG/pip_$name.log"; continue; }
            check_env "$name" "$py" "$code"
        fi
    else
        check_env "$name" "$py" "$code"
    fi
done

# ---------------------------------------------------------------------------------------------------
title "3. Data (src/2_preprocess.py, src/3_features.py, baseline/new_dataset/OULAD)"
missing_data=0
for d in "data/processed/simple|x59" "data/processed/oulad|x55"; do
    IFS='|' read -r dir x <<< "$d"
    miss=""
    for s in $SEEDS; do [[ -f "$dir/${x}_s$s.npz" ]] || miss+=" s$s"; done
    if [[ -z "$miss" ]]; then ok "$dir: ${x}_s*.npz of the 5 seeds"; else bad "$dir: ${x} missing for$miss (run the preprocessing of this dataset first)"; missing_data=1; fi
    [[ -f "$dir/events.csv" ]] && ok "$dir/events.csv (MST-GCN)" || { bad "$dir/events.csv missing (MST-GCN)"; missing_data=1; }
done
if has_variant orig; then
    raw=data/raw/xuetangx
    if [[ -f "$raw/prediction_log/.extracted" ]]; then ok "$raw/prediction_log extracted (VARIANT=orig)"
    elif [[ -f "$raw/prediction_data.tar.gz" ]]; then ok "$raw/prediction_data.tar.gz (extracted by the first orig features stage)"
    else bad "$raw/prediction_data.tar.gz missing (VARIANT=orig; python src/1_download.py)"; missing_data=1; fi
    [[ -f "$raw/course_info.csv" ]] && ok "$raw/course_info.csv" || { bad "$raw/course_info.csv missing (python src/1_download.py)"; missing_data=1; }
fi

# ---------------------------------------------------------------------------------------------------
# clones at the pinned commit + current patch, and the feature caches each run reads
# name | script | python | dataset | variant | cache test (relative to baseline/<model>/) per seed (%s) or once
CACHES=(
    "cfin|CFIN/run_cfin.sh|$PY_CFIN|xuetangx|x59|"
    "cfin_oulad|CFIN/run_cfin.sh|$PY_CFIN|oulad|x59|"
    "cfin_orig|CFIN/run_cfin.sh|$PY_CFIN|xuetangx|orig|dropout_prediction_orig/feat/test_feat.csv"
    "catfhn|CA-TFHN/run_catfhn.sh|$PY_CATFHN|xuetangx|x59|code/datastore/s%s/StrongClassmatesGraph.pkl"
    "catfhn_oulad|CA-TFHN/run_catfhn.sh|$PY_CATFHN|oulad|x59|code/datastore/oulad/s%s/StrongClassmatesGraph.pkl"
    "catfhn_orig|CA-TFHN/run_catfhn.sh|$PY_CATFHN|xuetangx|orig|code_orig/datastore/s%s/StrongClassmatesGraph.pkl"
    "mstgcn|MST-GCN/run_mstgcn.sh|$PY_MSTGCN|xuetangx|x59|code/cache/full/dgl_graph.bin"
    "mstgcn_oulad|MST-GCN/run_mstgcn.sh|$PY_MSTGCN|oulad|x59|code/cache/oulad/full/dgl_graph.bin"
    "mstgcn_orig|MST-GCN/run_mstgcn.sh|$PY_MSTGCN|xuetangx|orig|code_orig/cache/full/dgl_graph.bin"
)

if [[ "$MODE" == "setup" ]]; then
    title "4. Clones of the authors' code (pinned commit + our patch)"
    for spec in "${CACHES[@]}"; do
        IFS='|' read -r name script py dataset variant cache <<< "$spec"
        [[ "$dataset" == "oulad" ]] && continue          # same clone as the XuetangX x59 run
        has_variant "$variant" || continue
        if (cd "$ROOT" && VARIANT="$variant" PY="$py" bash "baseline/$script" setup) >>"$SLOG/clone_$name.log" 2>&1; then
            ok "$name: clone reset and patched"
        else
            bad "$name: setup failed, see $SLOG/clone_$name.log"
        fi
    done
fi

missing_seeds() {   # cache-pattern dir -> seeds whose cache file is missing ("" = all present)
    local pattern="$1" dir="$2" s out=""
    if [[ "$pattern" == *%s* ]]; then
        for s in $SEEDS; do [[ -f "$dir/$(printf "$pattern" "$s")" ]] || out+="$s "; done
    else
        [[ -f "$dir/$pattern" ]] || out="$SEEDS"
    fi
    echo "${out% }"
}

title "5. Features / graph caches"
for spec in "${CACHES[@]}"; do
    IFS='|' read -r name script py dataset variant cache <<< "$spec"
    has_variant "$variant" || continue
    if [[ -z "$cache" ]]; then ok "$name: reads ${dataset} X directly, no cache"; continue; fi
    dir="baseline/$(dirname "$script")"
    miss="$(missing_seeds "$cache" "$dir")"
    if [[ -z "$miss" ]]; then ok "$name: $(dirname "$cache" | sed 's#s%s#s<seed>#') ready"; continue; fi
    if [[ "$MODE" == "setup" && "$FEATURES" == "1" && "$missing_data" == "0" ]]; then
        echo "  building features of $name (seeds: $miss; log $SLOG/features_$name.log; can take long) ..."
        if (cd "$ROOT" && DATASET="$dataset" VARIANT="$variant" SEEDS="$miss" PY="$py" bash "baseline/$script" features) >>"$SLOG/features_$name.log" 2>&1 \
           && [[ -z "$(missing_seeds "$cache" "$dir")" ]]; then
            ok "$name: features built"
        else
            bad "$name: features failed, see $SLOG/features_$name.log"; tail -n 5 "$SLOG/features_$name.log" | sed 's/^/         /'
        fi
    else
        bad "$name: missing $dir/$cache (seeds: $miss); 'bash scripts/baselines.sh' builds it"
    fi
done

# ---------------------------------------------------------------------------------------------------
if [[ "$MODE" == "setup" && "$SMOKE" == "1" && "$FAIL" == "0" ]]; then
    title "6. Smoke tests (XuetangX X59, seed 1, one short epoch, then validation and test AUC)"
    for spec in "cfin|CFIN/run_cfin.sh|$PY_CFIN|outputs/baselines/CFIN" "catfhn|CA-TFHN/run_catfhn.sh|$PY_CATFHN|outputs/baselines/CA-TFHN" "mstgcn|MST-GCN/run_mstgcn.sh|$PY_MSTGCN|outputs/baselines/MST-GCN"; do
        IFS='|' read -r name script py out <<< "$spec"
        log="$SLOG/smoke_$name.log"; t0=$SECONDS
        (cd "$ROOT" && PY="$py" bash "baseline/$script" smoke) >"$log" 2>&1
        code=$?
        auc="$(tr '\r' '\n' < "$log" | grep -o 'test: auc=[0-9.]*' | tail -1)"
        if [[ $code -eq 0 && -n "$auc" ]]; then
            ok "$name smoke: $auc ($((SECONDS - t0)) s; low AUC is normal after 1 short epoch)"
        else
            bad "$name smoke failed (exit $code), see $log"; tr '\r' '\n' < "$log" | grep -v '^\s*$' | tail -n 6 | sed 's/^/         /'
        fi
        rm -rf "$ROOT/$out/smoke"                      # smoke rows never mix with the real results
    done
fi

# ---------------------------------------------------------------------------------------------------
title "Result: $PASS OK, $WARN WARN, $FAIL FAIL"
if (( FAIL > 0 )); then
    echo "Not ready. Fix the [FAIL] lines (logs in $SLOG), then: bash scripts/baselines.sh"
    exit 1
fi

if [[ "$MODE" != "run" ]]; then
    echo "Ready. Start the 9 runs (CFIN, CA-TFHN, MST-GCN x XuetangX X59 / OULAD X55 / XuetangX orig, 5 seeds):"
    echo "    bash scripts/baselines.sh run              (GPUS=\"0 1\" bash scripts/baselines.sh run  to spread them)"
    echo "Then follow them:"
    echo "    bash scripts/baselines.sh watch            (or: progress)"
    exit 0
fi

# ---------------------------------------------------------------------------------------------------
title "Start"
if driver_alive; then
    echo "A run is still going ($(last_rerun)). Follow it with: bash scripts/baselines.sh watch"
    echo "or stop it first: bash scripts/baselines.sh stop"
    exit 1
fi
GPUS="${GPUS:-$GPU}" PY_CFIN="$PY_CFIN" PY_CATFHN="$PY_CATFHN" PY_MSTGCN="$PY_MSTGCN" PY_SUMMARY="$PY_MSTGCN" \
    bash "$ROOT/scripts/run_baselines_rerun.sh" || exit 1
echo
echo "Follow: bash scripts/baselines.sh watch      Stop: bash scripts/baselines.sh stop"
