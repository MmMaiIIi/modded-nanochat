# Default intermediate artifacts directory is in ~/.cache/nanochat
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="$HOME/autodl-tmp/nanochat"
mkdir -p $NANOCHAT_BASE_DIR
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DOWNLOAD_TIMEOUT=120
export HF_HUB_ETAG_TIMEOUT=120
# check if FA3 can be import
# python -c "from kernels import get_kernel; k = get_kernel('varunneal/flash-attention-3'); print(k)"

# install uv (if not already installed)
pip install uv
# create a .venv local virtual environment (if it doesn't exist)
[ -d ".venv" ] || uv venv
# install the repo dependencies
uv sync --extra gpu
# activate venv so that `python` uses the project's venv instead of system python
source .venv/bin/activate

python -m nanochat.report reset

python -m nanochat.dataset -n 8
python -m nanochat.dataset -n 370 &
DATASET_DOWNLOAD_PID=$!
python -m scripts.tok_train
python -m scripts.tok_eval

OMP_NUM_THREADS=1 torchrun --standalone --nproc_per_node=1 -m scripts.base_train -- \
    --depth=20 \
    --run="d20" \
    --model-tag="d20" \
    --core-metric-every=999999 \
    --sample-every=-1 \
    --save-every=-1 \