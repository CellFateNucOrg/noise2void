# noise2void

Scripts for denoising microscopy images with [noise2void](https://github.com/juglab/n2v) on the IZB cluster. Images can have up to five dimensions (time, channel, z, y, x) and can be in any format [bioio](https://github.com/bioio-devs/bioio) reads (nd2, czi, lif, tif). Based on a notebook by Lucien Hinderling (Pertz group) and the example scripts in the n2v repository. The original 3D-only version of these scripts is kept on the [jenny_v1](https://github.com/CellFateNucOrg/noise2void/tree/jenny_v1) branch.

## Contents

| File | What it does |
|------|--------------|
| `get_training_region.ijm` | Fiji macro to cut out a training region from one of your images |
| `n2v_train.sh` | Slurm job script: trains one model per channel (calls `n2v_train.py`) |
| `n2v_train.py` | Trains a 2D or 3D noise2void model for one channel |
| `n2v_denoise.sh` | Slurm job script: denoises all images in a folder (calls `n2v_denoise.py`) |
| `n2v_denoise.py` | Denoises one image, each channel with its own model |

## Installation

You need conda or [mamba](https://mamba.readthedocs.io/en/latest/mamba-installation.html). The commands below use mamba; you can substitute *conda* for *mamba*. The installation follows the instructions of the [n2v](https://github.com/juglab/n2v) repository and the [tensorflow](https://www.tensorflow.org/install/pip) page.

To install the GPU-enabled packages, first ssh into the GPU node izbdelhi. Then create an environment with the packages needed to read and write images:
```
mamba create -n "n2v" python=3.9
mamba activate n2v
pip install bioio bioio-nd2 bioio-czi bioio-lif bioio-tifffile tifffile matplotlib numpy
```

Next install tensorflow. CUDA and tensorflow must be compatible with the GPU drivers on the server: check the installed version with `nvidia-smi` and look up compatible versions [here](https://www.tensorflow.org/install/source#tested_build_configurations).
```
mamba install -c conda-forge cudatoolkit=11.8.0
python3 -m pip install nvidia-cudnn-cu11==8.6.0.163 tensorflow[and-cuda]==2.13.0
```

Make the CUDA libraries available as described in the tensorflow docs:
```
mkdir -p $CONDA_PREFIX/etc/conda/activate.d
echo 'CUDNN_PATH=$(dirname $(python -c "import nvidia.cudnn;print(nvidia.cudnn.__file__)"))' > $CONDA_PREFIX/etc/conda/activate.d/env_vars.sh
echo 'export LD_LIBRARY_PATH=$CUDNN_PATH/lib:$CONDA_PREFIX/lib/:$LD_LIBRARY_PATH' >> $CONDA_PREFIX/etc/conda/activate.d/env_vars.sh
source $CONDA_PREFIX/etc/conda/activate.d/env_vars.sh
```

Check that tensorflow sees the GPU:
```
python3 -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```
This should print something like `[PhysicalDevice(name='/physical_device:GPU:0', device_type='GPU'), ...]`. Warnings about AVX2 and TensorRT can be ignored.

Finally install n2v:
```
pip install n2v
```

## Getting the scripts

Clone the repository into a folder of your choice (for example next to your image folders):
```
git clone git@github.com:CellFateNucOrg/noise2void.git
cd noise2void
```
To update the scripts later, run `git pull` inside this folder.

## Training

Every new combination of fluorophore, microscope and imaging settings needs its own model. You train one model per channel.

### 1. Set up the model folder

Create a model folder, with one sub-folder per channel and a `train_imgs` folder inside each. For example, for a model for strain 1273 imaged in red and green:
```
n2v_1273/
├── red/
│   └── train_imgs/
└── green/
    └── train_imgs/
```
This folder is the `MODEL_BASE_DIR` used by both job scripts. After training, the trained model for each channel is saved in its channel folder.

To reuse a trained channel model in a new model folder (for example for another strain with the same marker), copy that channel's folder (e.g. `green/`) into the new model folder.

### 2. Create training images

1. Open one of your raw images in Fiji. Do **not** tick *Use virtual stack*. For a z-stack, move to one of the central planes.
2. Drag `get_training_region.ijm` into Fiji and click *Run*. The macro enhances the contrast and draws a 768 × 768 pixel square.
3. Move the square to a region with both signal and background (do not change its size) and click *OK*.
4. The macro crops the image and splits the channels. Save each channel as a .tif into the matching `train_imgs` folder (e.g. the green channel into `green/train_imgs/`).

You can put several training images in a `train_imgs` folder; all of them are used. For 3D training the z-stack needs at least 32 planes.

### 3. Run the training

Open `n2v_train.sh` in a text editor and set:

| Variable | Meaning |
|----------|---------|
| `MODEL_BASE_DIR` | Path to the model folder (on a mounted drive, replace `/Volumes` with `/mnt`) |
| `CHANNELS` | Channels to train, separated by spaces, e.g. `(red green)`. Must match the sub-folder names |
| `DIMS` | `ZYX` for z-stacks (3D model) or `YX` for single-plane images (2D model) |
| `EPOCHS` | Number of training epochs (default 75) |

Then log into the cluster, go to the folder with the scripts and submit the job:
```
cd noise2void
sbatch n2v_train.sh
```

Training usually takes 2–3 hours per channel. When it is finished, look at the loss plot `<model folder>_<channel>_loss.png` in each channel folder. The training and validation curves should flatten out and converge towards the end. If they do not, increase `EPOCHS` and train again. Even when the plot is not perfect, the denoising is often still good.

## Denoising

Open `n2v_denoise.sh` in a text editor and set:

| Variable | Meaning |
|----------|---------|
| `IMG_DIR` | Folder with the raw images to denoise |
| `MODEL_BASE_DIR` | The same model folder used for training |
| `CHANNEL_LIST` | One name per channel, **in the order the channels appear in the image**. Use `skip` for channels that should not be denoised (e.g. brightfield): they are copied unchanged |
| `FILE_PATTERN` | Which files to process, e.g. `"*.nd2"` |
| `NO_PLOT` | Set to `true` to skip the input vs. prediction plots |

Then submit the job from the scripts folder:
```
sbatch n2v_denoise.sh
```

The results are written to `IMG_DIR/N2V/`:
- `denoised/<image>_n2v.tif`: the denoised image with all channels, time points and z-planes, as an ImageJ hyperstack with the original pixel size
- `inputPredict/<image>_<channel>.png`: maximum projection of the raw and the denoised first time point, for a quick visual check

A model trained in 3D denoises z-stacks; a model trained in 2D denoises each plane separately.

# IMPORTANT!
Use the denoised images to detect objects and create masks, but always measure intensities on the **raw** images!
