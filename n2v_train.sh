#!/bin/bash
#SBATCH --job-name=n2v_train
#SBATCH --time=1-00:00:00
#SBATCH --mem=64GB
#SBATCH --gres=gpu:1
# To request a specific GPU type use e.g. --gres=gpu:rtx6000:1

# Train one noise2void model per channel.
# Submit from the folder containing the scripts:  sbatch n2v_train.sh

# ---- Settings to change ------------------------------------------------------
# Folder with one sub-folder per channel, each containing a train_imgs folder:
#   MODEL_BASE_DIR/green/train_imgs/*.tif, MODEL_BASE_DIR/red/train_imgs/*.tif
# On a mounted drive, replace /Volumes with /mnt
MODEL_BASE_DIR=

# Channels to train (space-separated, same names as the sub-folders)
CHANNELS=(red green)

# ZYX for z-stacks (3D model), YX for single-plane images (2D model)
DIMS=ZYX

# Number of training epochs (increase if the loss plot has not flattened out)
EPOCHS=75

# Path to the conda/mamba environment activation
CONDA_ACTIVATE=$HOME/miniforge3/bin/activate
ENV_NAME=n2v
# ------------------------------------------------------------------------------

if [ -z "$MODEL_BASE_DIR" ]; then
  echo "Please set MODEL_BASE_DIR in n2v_train.sh"
  exit 1
fi

SCRIPT_DIR=${SLURM_SUBMIT_DIR:-$(dirname "$0")}
source "$CONDA_ACTIVATE" "$ENV_NAME"

for CHANNEL in "${CHANNELS[@]}"
do
  echo "Training ${CHANNEL} channel"
  python "$SCRIPT_DIR/n2v_train.py" --model_base_dir "$MODEL_BASE_DIR" --channel "$CHANNEL" --dims "$DIMS" --epochs "$EPOCHS"
done
