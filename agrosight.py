"""Shared AgroSight code: dataset loading, satellite patches and the model."""
import glob
import os

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

IMAGE_SIZE = 224
SATELLITE_SIZE = 64
BATCH_SIZE = 64
SEED = 42


def load_dataframe(data_dir):
    """List every PlantVillage image with its label (the folder name)."""
    paths, labels = [], []
    for folder in sorted(os.listdir(data_dir)):
        folder_path = os.path.join(data_dir, folder)
        if not os.path.isdir(folder_path):
            continue
        for name in sorted(os.listdir(folder_path), key=str.upper):
            path = os.path.join(folder_path, name)
            if os.path.isfile(path):
                paths.append(path)
                labels.append(folder)
    if not paths:
        raise SystemExit(f"No images found in {data_dir}")
    return pd.DataFrame({"imagepaths": paths, "label": labels})


def split_dataframe(df):
    """Stratified 80/10/10 train, validation and test split."""
    train_df, rest = train_test_split(
        df, test_size=0.2, shuffle=True, stratify=df["label"], random_state=SEED)
    valid_df, test_df = train_test_split(
        rest, test_size=0.5, shuffle=True, stratify=rest["label"], random_state=SEED)
    return train_df, valid_df, test_df


def load_satellite_patches(satellite_dir, limit=200):
    """Load Sentinel-2 patches as (red, green, blue, near-infrared) arrays."""
    patches = []
    for folder in glob.glob(os.path.join(satellite_dir, "*", "*"))[:limit]:
        bands = []
        for band in ("B4", "B3", "B2", "B8"):
            path = os.path.join(folder, f"{band}.tif")
            if not os.path.exists(path):
                break
            values = np.array(Image.open(path)).astype(np.float32) / 10000.0
            resized = Image.fromarray(values).resize(
                (SATELLITE_SIZE, SATELLITE_SIZE), Image.Resampling.BILINEAR)
            bands.append(np.array(resized))
        if len(bands) == 4:
            patches.append(np.stack(bands, axis=-1))
    if not patches:
        raise SystemExit(f"No satellite patches found in {satellite_dir}")
    return np.array(patches, dtype=np.float32)


def sample_satellite(patches, count, rng):
    """Pick random patches, or random noise when no patches are available.

    PlantVillage images have no location, so a patch cannot be matched to a leaf.
    """
    if patches is None:
        return rng.random((count, SATELLITE_SIZE, SATELLITE_SIZE, 4), dtype=np.float32)
    return patches[rng.integers(0, len(patches), size=count)]


def build_model(num_classes):
    """MobileNetV2 leaf branch + small satellite CNN, joined before the classifier."""
    from tensorflow.keras import Input, Model, layers
    from tensorflow.keras.applications import MobileNetV2

    leaf_input = Input((IMAGE_SIZE, IMAGE_SIZE, 3), name="leaf_input")
    base = MobileNetV2(input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3),
                       include_top=False, weights="imagenet")
    base.trainable = False
    x1 = base(leaf_input, training=False)
    x1 = layers.GlobalAveragePooling2D(name="leaf_gap")(x1)
    x1 = layers.Dense(256, activation="relu", name="leaf_dense")(x1)
    x1 = layers.Dropout(0.3, name="leaf_dropout")(x1)

    sat_input = Input((SATELLITE_SIZE, SATELLITE_SIZE, 4), name="satellite_input")
    x2 = layers.Conv2D(32, 3, padding="same", activation="relu", name="sat_conv1")(sat_input)
    x2 = layers.BatchNormalization(name="sat_bn1")(x2)
    x2 = layers.MaxPooling2D(2, name="sat_pool1")(x2)
    x2 = layers.Conv2D(64, 3, padding="same", activation="relu", name="sat_conv2")(x2)
    x2 = layers.BatchNormalization(name="sat_bn2")(x2)
    x2 = layers.GlobalAveragePooling2D(name="sat_gap")(x2)
    x2 = layers.Dense(64, activation="relu", name="sat_dense")(x2)

    x = layers.concatenate([x1, x2], name="fusion")
    x = layers.Dense(128, activation="relu", name="fusion_dense")(x)
    x = layers.Dropout(0.3, name="fusion_dropout")(x)
    output = layers.Dense(num_classes, activation="softmax", name="prediction")(x)
    return Model([leaf_input, sat_input], output)
