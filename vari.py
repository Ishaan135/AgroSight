"""Vegetation heatmap from an ordinary RGB photo. Example: python vari.py field.jpg"""
import argparse

import numpy as np
from PIL import Image


def vari(rgb):
    """VARI = (green - red) / (green + red - blue), clipped to [-0.5, 0.5]."""
    red, green, blue = (rgb[..., i].astype(np.float32) for i in range(3))
    bottom = green + red - blue
    safe = np.where(np.abs(bottom) < 1e-6, 1.0, bottom)
    return np.clip(np.where(np.abs(bottom) < 1e-6, 0.0, (green - red) / safe), -0.5, 0.5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image")
    parser.add_argument("--output", default="vari_heatmap.png")
    args = parser.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rgb = np.array(Image.open(args.image).convert("RGB")) / 255.0
    fig, (left, right) = plt.subplots(1, 2, figsize=(14, 6))
    left.imshow(rgb)
    left.set_title("Photo")
    heatmap = right.imshow(vari(rgb), cmap="RdYlGn", vmin=-0.5, vmax=0.5)
    right.set_title("VARI")
    for axis in (left, right):
        axis.axis("off")
    fig.colorbar(heatmap, ax=right, fraction=0.046)
    fig.savefig(args.output, dpi=150, bbox_inches="tight")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
