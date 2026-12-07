#!/usr/bin/env python3
"""Train a noise2void model for one channel.

Training images are read from  <model_base_dir>/<channel>/train_imgs/*.tif
The trained model is written to <model_base_dir>/<channel>/
A plot of the training and validation loss is saved in the same folder.

Use --dims ZYX for z-stacks (3D model) and --dims YX for single planes (2D model).
"""
import argparse
import os
import ssl
from os.path import basename, isdir, join, normpath

import matplotlib
matplotlib.use("Agg")  # no display on the cluster
import matplotlib.pyplot as plt
from csbdeep.utils import plot_history
from n2v.internals.N2V_DataGenerator import N2V_DataGenerator
from n2v.models import N2V, N2VConfig

os.environ["TF_XLA_FLAGS"] = "--tf_xla_enable_xla_devices"
ssl._create_default_https_context = ssl._create_unverified_context

# Patch size used for training. The training images must be at least this big
# in every dimension (the Fiji macro crops 768 x 768 pixels, i.e. 12 x 12 patches).
PATCH_SHAPES = {
    "ZYX": (32, 64, 64),
    "YX": (64, 64),
}


def n2v_train(model_base_dir, channel, dims="ZYX", epochs=75, steps_per_epoch=200):
    model_base_dir = normpath(model_base_dir)
    channel_dir = join(model_base_dir, channel)
    train_dir = join(channel_dir, "train_imgs")
    if not isdir(train_dir):
        raise FileNotFoundError(f"Training image folder not found: {train_dir}")

    # Load all .tif files in the training folder
    datagen = N2V_DataGenerator()
    imgs = datagen.load_imgs_from_directory(directory=train_dir, dims=dims)
    print(f"Loaded {len(imgs)} training image(s); shape of first image: {imgs[0].shape}")

    # Cut the training images into non-overlapping patches and split them
    # 80 % / 20 % into a training and a validation set
    patch_shape = PATCH_SHAPES[dims]
    patches = datagen.generate_patches_from_list(imgs, shape=patch_shape)
    n_patches = len(patches)
    n_train = int(n_patches * 0.8)
    train_patches = patches[:n_train]
    val_patches = patches[n_train:]
    print(f"Patches: {n_patches} total, {len(train_patches)} for training, {len(val_patches)} for validation")
    if len(val_patches) == 0:
        raise ValueError("Not enough patches for a validation set: use larger or more training images.")

    config = N2VConfig(
        train_patches,
        unet_kern_size=3,
        train_steps_per_epoch=steps_per_epoch,  # more steps may give better results but take longer
        train_epochs=epochs,  # enough when the loss plot has flattened out
        train_loss="mse",
        batch_norm=True,
        train_batch_size=32,
        n2v_perc_pix=0.198,
        n2v_patch_shape=patch_shape,
        n2v_manipulator="uniform_withCP",
        n2v_neighborhood_radius=5,
    )

    # The model is saved in <model_base_dir>/<channel>/
    model = N2V(config=config, name=channel, basedir=model_base_dir)
    history = model.train(train_patches, val_patches)

    # Plot training and validation loss
    plt.figure(figsize=(16, 5))
    plot_history(history, ["loss", "val_loss"])
    plot_path = join(channel_dir, f"{basename(model_base_dir)}_{channel}_loss.png")
    plt.savefig(plot_path)
    plt.close()
    print(f"Model saved in {channel_dir}")
    print(f"Loss plot saved as {plot_path}")


def get_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-m", "--model_base_dir", required=True,
                        help="Folder containing one sub-folder per channel")
    parser.add_argument("-c", "--channel", required=True,
                        help="Name of the channel to train (= name of its sub-folder)")
    parser.add_argument("--dims", choices=sorted(PATCH_SHAPES), default="ZYX",
                        help="ZYX for z-stacks (3D model), YX for single planes (2D model). Default: ZYX")
    parser.add_argument("--epochs", type=int, default=75, help="Number of training epochs. Default: 75")
    parser.add_argument("--steps", type=int, default=200, help="Training steps per epoch. Default: 200")
    return parser.parse_args()


def main():
    args = get_args()
    n2v_train(args.model_base_dir, args.channel, dims=args.dims,
              epochs=args.epochs, steps_per_epoch=args.steps)


if __name__ == "__main__":
    main()
