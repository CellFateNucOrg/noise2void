#!/bin/bash
#SBATCH --job-name=n2v_denoise
#SBATCH --time=1-00:00:00
#SBATCH --mem=128GB
#SBATCH --gres=gpu:1

# Denoise all images in a folder with trained noise2void models.
# Submit from the folder containing the scripts:  sbatch n2v_denoise.sh

# ---- Settings to change ------------------------------------------------------
# Folder containing the raw images (results go to IMG_DIR/N2V/denoised)
# On a mounted drive, replace /Volumes with /mnt
IMG_DIR=

# Same folder as MODEL_BASE_DIR in n2v_train.sh
MODEL_BASE_DIR=

# One name per channel, in the order the channels appear in the images.
# Use "skip" for channels that should not be denoised (e.g. brightfield).
CHANNEL_LIST=(red green)

# Which files to denoise (shell pattern), e.g. "*.nd2" or "*.czi"
FILE_PATTERN="*.nd2"

# Set to true to skip the input vs. prediction plots
NO_PLOT=false

# Path to the conda/mamba environment activation
CONDA_ACTIVATE=$HOME/miniforge3/bin/activate
ENV_NAME=n2v
# ------------------------------------------------------------------------------

if [ -z "$IMG_DIR" ] || [ -z "$MODEL_BASE_DIR" ]; then
  echo "Please set IMG_DIR and MODEL_BASE_DIR in n2v_denoise.sh"
  exit 1
fi

SCRIPT_DIR=${SLURM_SUBMIT_DIR:-$(dirname "$0")}
source "$CONDA_ACTIVATE" "$ENV_NAME"

PLOT_FLAG=""
if [ "$NO_PLOT" = true ]; then
  PLOT_FLAG="--no_plot"
fi

# Only regular files directly in IMG_DIR (not the N2V output folder)
find "$IMG_DIR" -maxdepth 1 -type f -name "$FILE_PATTERN" | sort | while read -r IMG_PATH
do
  IMG_NAME=$(basename "$IMG_PATH")
  echo "Processing $IMG_NAME"
  python "$SCRIPT_DIR/n2v_denoise.py" -d "$IMG_DIR" -i "$IMG_NAME" -m "$MODEL_BASE_DIR" -c "${CHANNEL_LIST[@]}" $PLOT_FLAG < /dev/null
done
