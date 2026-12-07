#!/usr/bin/env python3
"""Denoise one image with trained noise2void models (one model per channel).

Any format bioio can read (nd2, czi, lif, tif, ...) with up to 5 dimensions
(time, channel, z, y, x) is accepted. Each channel is denoised with the model
of the same name in <model_base_dir>/<channel>/. Use the channel name "skip"
for channels that should not be denoised (e.g. brightfield); they are copied
to the output unchanged.

Output (in <img_dir>/N2V/):
  denoised/<image>_n2v.tif       denoised image, all channels, ImageJ hyperstack
  inputPredict/<image>_<ch>.png  max projection of input vs. denoised (optional)
"""
import argparse
import os
from os import makedirs
from os.path import join, splitext

import numpy as np

os.environ["TF_XLA_FLAGS"] = "--tf_xla_enable_xla_devices"

SKIP = "skip"


def load_model(model_base_dir, channel):
    from n2v.models import N2V
    model = N2V(config=None, name=channel, basedir=model_base_dir)
    print(f"Loaded {model.config.n_dim}D model for channel '{channel}'")
    return model


def denoise_stack(model, stack):
    """Denoise one ZYX stack with a 2D or 3D model."""
    if model.config.n_dim == 3:
        if stack.shape[0] < 2:
            raise ValueError("A 3D model cannot denoise a single plane: train a 2D model (--dims YX) instead.")
        return model.predict(stack, axes="ZYX", n_tiles=(1, 4, 4))
    # 2D model: denoise plane by plane
    return np.stack([model.predict(plane, axes="YX", n_tiles=(4, 4)) for plane in stack])


def plot_input_predict(raw, denoised, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.figure(figsize=(30, 15))
    for i, (data, title) in enumerate([(raw, "Input"), (denoised, "Prediction")]):
        proj = np.max(data, axis=0)
        plt.subplot(1, 2, i + 1)
        plt.imshow(proj, cmap="gray", vmin=np.percentile(proj, 0.1), vmax=np.percentile(proj, 99.9))
        plt.title(title)
    plt.savefig(path)
    plt.close()


def n2v_denoise(img_dir, img_name, channel_list, model_base_dir, plot=True):
    from bioio import BioImage
    from tifffile import imwrite

    img = BioImage(join(img_dir, img_name))
    n_t, n_c, n_z, n_y, n_x = img.shape  # bioio always returns TCZYX
    print(f"{img_name}: T={n_t} C={n_c} Z={n_z} Y={n_y} X={n_x}")
    if len(channel_list) != n_c:
        raise ValueError(f"The image has {n_c} channel(s) but {len(channel_list)} channel name(s) "
                         f"were given ({' '.join(channel_list)}). Give one name per channel, in order; "
                         f"use '{SKIP}' for channels that should not be denoised.")

    base_name = splitext(img_name)[0]
    out_dir = join(img_dir, "N2V", "denoised")
    plot_dir = join(img_dir, "N2V", "inputPredict")
    makedirs(out_dir, exist_ok=True)
    if plot:
        makedirs(plot_dir, exist_ok=True)

    # ImageJ hyperstacks use the axis order TZCYX
    denoised = np.zeros((n_t, n_z, n_c, n_y, n_x), dtype=np.float32)
    for c, channel in enumerate(channel_list):
        model = None if channel.lower() == SKIP else load_model(model_base_dir, channel)
        for t in range(n_t):
            # Load one ZYX stack at a time to keep memory use low for large files
            stack = np.asarray(img.get_image_dask_data("ZYX", T=t, C=c).compute())
            if model is None:
                denoised[t, :, c] = stack
                continue
            print(f"Denoising channel '{channel}', time point {t + 1}/{n_t}")
            result = denoise_stack(model, stack)
            denoised[t, :, c] = result
            if plot and t == 0:
                plot_input_predict(stack, result, join(plot_dir, f"{base_name}_{channel}.png"))

    # Keep the pixel size so the denoised image is calibrated like the raw one
    px = img.physical_pixel_sizes
    kwargs = {"imagej": True, "metadata": {"axes": "TZCYX", "unit": "um"}}
    if px.X and px.Y:
        kwargs["resolution"] = (1 / px.X, 1 / px.Y)
    if px.Z:
        kwargs["metadata"]["spacing"] = px.Z
    out_path = join(out_dir, f"{base_name}_n2v.tif")
    imwrite(out_path, denoised, **kwargs)
    print(f"Saved {out_path}")


def get_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-d", "--img_dir", required=True, help="Folder containing the image")
    parser.add_argument("-i", "--img_name", required=True, help="File name of the image to denoise")
    parser.add_argument("-m", "--model_base_dir", required=True,
                        help="Folder containing one model sub-folder per channel")
    parser.add_argument("-c", "--channel_list", nargs="+", required=True,
                        help=f"Channel names in the order they appear in the image ('{SKIP}' = do not denoise)")
    parser.add_argument("--no_plot", action="store_true",
                        help="Do not save the input vs. prediction plots")
    return parser.parse_args()


def main():
    args = get_args()
    n2v_denoise(args.img_dir, os.path.basename(args.img_name), args.channel_list,
                args.model_base_dir, plot=not args.no_plot)


if __name__ == "__main__":
    main()
