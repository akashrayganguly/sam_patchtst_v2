#!/bin/bash
#===============================================================================
# SLURM SCRIPT FOR PatchSAMformer + SAM SUPERVISED TRAINING ON ETTh1
#
# PatchSAMformer = SAMformer's channel-attention + σReparam + SAM, with
# PatchTST-style patch embedding, learned positional encoding, per-token FFN
# on d, and the flatten head.  See models/PatchSAMformer.py and
# layers/PatchSAMformer_backbone.py for the architecture.
#
# This is a single-GPU job (PatchSAMformer on ETTh1 is small: 7 channels,
# d_model=16, d_ff=128, ~few-million params even with attention on).
# SAM doubles per-iter wall-clock; we budget accordingly.
#
# USAGE:
#   sbatch run_patchsamformer_etth1.slurm                       # defaults: SAM on, rho=0.2
#   RHO=0.5 sbatch run_patchsamformer_etth1.slurm               # override rho
#   USE_SAM=0 sbatch run_patchsamformer_etth1.slurm             # baseline run (no SAM)
#   USE_ATTENTION=0 sbatch run_patchsamformer_etth1.slurm       # ablate channel-attention
#   USE_FFN=0 sbatch run_patchsamformer_etth1.slurm             # ablate FFN
#   SIGMA_REPARAM=0 sbatch run_patchsamformer_etth1.slurm       # turn off σReparam
#   ADAPTIVE=1 sbatch run_patchsamformer_etth1.slurm            # use ASAM
#===============================================================================

#SBATCH --job-name=psamf-etth1
#SBATCH --mail-user=shivansh@prl.res.in
#SBATCH --mail-type=END,FAIL
#SBATCH --partition=gpulong
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04-00:00:00                # SAM ~2× slower: allow 4 days
#SBATCH --output=logs/patchsamformer_etth1_%j.log
#SBATCH --error=logs/patchsamformer_etth1_%j.error

#===============================================================================
# HEADER
#===============================================================================
echo "=========================================================================="
echo "    PatchSAMformer + SAM SUPERVISED TRAINING — ETTh1"
echo "=========================================================================="
echo "Job ID:     $SLURM_JOB_ID"
echo "Node:       $(hostname)"
echo "Start time: $(date)"
echo "=========================================================================="

#===============================================================================
# SETUP
#===============================================================================
mkdir -p logs/LongForecasting

# ---- Edit this path to wherever you cloned yuqinie98/PatchTST ---------------
WORK_DIR="/home/akashg/time-series/python-files/sam_patchtst_v2/PatchTST_supervised"
# -----------------------------------------------------------------------------

cd "$WORK_DIR" || { echo "ERROR: Cannot cd to $WORK_DIR"; exit 1; }
echo "Working directory: $(pwd)"

# ---- Conda environment -------------------------------------------------------
source /home/akashg/miniconda3/etc/profile.d/conda.sh
conda activate informerworking

echo "Python:  $(which python)"
echo "Version: $(python --version 2>&1)"
echo "PyTorch: $(python -c 'import torch; print(torch.__version__)')"
echo "CUDA:    $(python -c 'import torch; print(torch.cuda.is_available())')"
echo "GPUs:    $(python -c 'import torch; print(torch.cuda.device_count())')"
echo "=========================================================================="

# Sanity-check that the new files are in place
for f in models/PatchSAMformer.py layers/PatchSAMformer_backbone.py \
         layers/sigma_reparam.py utils/sam.py utils/attn_stats.py \
         exp/exp_main_sam.py run_longExp_sam.py; do
    if [ ! -f "$f" ]; then
        echo "ERROR: $WORK_DIR/$f is missing. Drop the PatchSAMformer files in first."
        exit 1
    fi
done

if [ ! -f "dataset/ETTh1.csv" ]; then
    echo "ERROR: dataset/ETTh1.csv not found at $WORK_DIR/dataset/"
    exit 1
fi
echo "All required files present."
echo "=========================================================================="

#===============================================================================
# CONFIGURATION (env overrides)
#===============================================================================
USE_SAM="${USE_SAM:-1}"
RHO="${RHO:-0.25}"
ADAPTIVE="${ADAPTIVE:-0}"

USE_ATTENTION="${USE_ATTENTION:-1}"
USE_FFN="${USE_FFN:-1}"
SIGMA_REPARAM="${SIGMA_REPARAM:-1}"
N_HEADS_ATTN="${N_HEADS_ATTN:-1}"
MONITOR_ATTN_EVERY="${MONITOR_ATTN_EVERY:-100}"

SAM_FLAGS=""
if [ "$USE_SAM" -eq 1 ]; then
    SAM_FLAGS="--use_sam --rho $RHO"
    if [ "$ADAPTIVE" -eq 1 ]; then SAM_FLAGS="$SAM_FLAGS --adaptive_sam"; fi
    TRAIN_EPOCHS=150
    PATIENCE=20
    echo "SAM:          ENABLED  rho=$RHO  adaptive=$ADAPTIVE"
else
    TRAIN_EPOCHS=100
    PATIENCE=20
    echo "SAM:          DISABLED (baseline)"
fi

echo "ARCHITECTURE TOGGLES"
echo "  use_attention:  $USE_ATTENTION"
echo "  use_ffn:        $USE_FFN"
echo "  sigma_reparam:  $SIGMA_REPARAM"
echo "  n_heads_attn:   $N_HEADS_ATTN"
echo "  monitor_every:  $MONITOR_ATTN_EVERY iters"
echo "=========================================================================="

#===============================================================================
# HYPERPARAMETERS  (PatchTST/42 defaults; small model intentional on ETTh1)
#   patches: (336 - 16)/8 + 1 = 41, + 1 from end-padding = 42 patches
#===============================================================================
MODEL_NAME=PatchSAMformer
SEQ_LEN=336
RANDOM_SEED=2021
ROOT_PATH=./dataset/
DATA_PATH=ETTh1.csv
MODEL_ID=ETTh1
DATA_NAME=ETTh1

echo "Model:        $MODEL_NAME"
echo "Look-back:    seq_len=$SEQ_LEN"
echo "Patch:        len=16  stride=8  -> 42 patches"
echo "Embed:        d_model=16  d_ff=128"
echo "Horizons:     96 192 336 720"
echo "Epochs:       $TRAIN_EPOCHS  patience=$PATIENCE  batch=128  lr=1e-4"
echo "=========================================================================="

#===============================================================================
# TRAINING LOOP — 4 prediction horizons
#===============================================================================
for PRED_LEN in 96 192 336 720; do

    echo ""
    echo ">>> Starting pred_len=$PRED_LEN at $(date)"
    echo "------------------------------------------------------------"

    python -u run_longExp_sam.py \
        --random_seed   $RANDOM_SEED \
        --is_training   1 \
        --root_path     "$ROOT_PATH" \
        --data_path     "$DATA_PATH" \
        --model_id      "${MODEL_ID}_${SEQ_LEN}_${PRED_LEN}" \
        --model         "$MODEL_NAME" \
        --data          "$DATA_NAME" \
        --features      M \
        --seq_len       $SEQ_LEN \
        --pred_len      $PRED_LEN \
        --label_len     48 \
        --enc_in        7 \
        --d_model       64 \
        --d_ff          128 \
        --patch_len     16 \
        --stride        8 \
        --padding_patch end \
        --revin         1 \
        --affine        0 \
        --use_attention $USE_ATTENTION \
        --use_ffn       $USE_FFN \
        --sigma_reparam $SIGMA_REPARAM \
        --n_heads_attn  $N_HEADS_ATTN \
        --monitor_attn_every $MONITOR_ATTN_EVERY \
        --dropout       0.3 \
        --fc_dropout    0.3 \
        --head_dropout  0.0 \
        --des           Exp \
        --train_epochs  $TRAIN_EPOCHS \
        --patience      $PATIENCE \
        --itr           1 \
        --batch_size    128 \
        --learning_rate 1e-4 \
        --lradj         TST \
        --pct_start     0.3 \
        $SAM_FLAGS \
        2>&1 | tee "logs/LongForecasting/${MODEL_NAME}_${MODEL_ID}_${SEQ_LEN}_${PRED_LEN}_sam${USE_SAM}_rho${RHO}_attn${USE_ATTENTION}_ffn${USE_FFN}.log"

    echo ">>> Finished pred_len=$PRED_LEN at $(date)"

done

#===============================================================================
# SUMMARY
#===============================================================================
EXIT_CODE=$?
echo ""
echo "=========================================================================="
echo "JOB SUMMARY"
echo "=========================================================================="
echo "End time:  $(date)"
echo "Exit code: $EXIT_CODE"
echo "Toggles:   sam=$USE_SAM rho=$RHO adaptive=$ADAPTIVE attn=$USE_ATTENTION ffn=$USE_FFN sr=$SIGMA_REPARAM"

if [ $EXIT_CODE -eq 0 ]; then
    echo "ALL 4 HORIZONS COMPLETED SUCCESSFULLY"
    echo "Results appended to: $WORK_DIR/result.txt"
    echo "Per-run logs:        $WORK_DIR/logs/LongForecasting/"
    echo "Checkpoints + attn stats: $WORK_DIR/checkpoints/"
else
    echo "TRAINING FAILED — check logs/patchsamformer_etth1_${SLURM_JOB_ID}.error"
fi
echo "=========================================================================="
exit $EXIT_CODE
