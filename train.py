"""Train AgroSight. Example: python train.py --data path/to/plantvillage/color"""
import argparse

import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.preprocessing.image import ImageDataGenerator

import agrosight as ag


def paired_batches(images, patches, seed):
    rng = np.random.default_rng(seed)
    while True:
        leaves, labels = next(images)
        yield (leaves, ag.sample_satellite(patches, len(leaves), rng)), labels


def make_dataset(df, datagen, patches, classes, shuffle):
    def generate():
        images = datagen.flow_from_dataframe(
            df, x_col="imagepaths", y_col="label", classes=classes,
            target_size=(ag.IMAGE_SIZE, ag.IMAGE_SIZE), batch_size=ag.BATCH_SIZE,
            class_mode="categorical", shuffle=shuffle)
        return paired_batches(images, patches, ag.SEED)

    size, sat = ag.IMAGE_SIZE, ag.SATELLITE_SIZE
    signature = ((tf.TensorSpec((None, size, size, 3), tf.float32),
                  tf.TensorSpec((None, sat, sat, 4), tf.float32)),
                 tf.TensorSpec((None, len(classes)), tf.float32))
    return tf.data.Dataset.from_generator(
        generate, output_signature=signature).prefetch(tf.data.AUTOTUNE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="PlantVillage 'color' folder")
    parser.add_argument("--satellite", help="folder of Sentinel-2 patches (default: random noise)")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--steps", type=int, help="limit steps per epoch, for a quick trial")
    parser.add_argument("--output", default="models/agrosight_new.keras")
    args = parser.parse_args()

    df = ag.load_dataframe(args.data)
    classes = sorted(df["label"].unique())
    train_df, valid_df, _ = ag.split_dataframe(df)
    patches = ag.load_satellite_patches(args.satellite) if args.satellite else None

    augment = ImageDataGenerator(
        rescale=1 / 255, rotation_range=30, width_shift_range=0.2, height_shift_range=0.2,
        shear_range=0.15, zoom_range=0.2, horizontal_flip=True, fill_mode="nearest")
    plain = ImageDataGenerator(rescale=1 / 255)

    model = ag.build_model(len(classes))
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss="categorical_crossentropy", metrics=["accuracy"])
    model.fit(
        make_dataset(train_df, augment, patches, classes, True),
        steps_per_epoch=args.steps or len(train_df) // ag.BATCH_SIZE,
        validation_data=make_dataset(valid_df, plain, patches, classes, False),
        validation_steps=args.steps or len(valid_df) // ag.BATCH_SIZE,
        epochs=args.epochs,
        callbacks=[EarlyStopping(patience=3, restore_best_weights=True, verbose=1),
                   ReduceLROnPlateau(factor=0.3, patience=2, verbose=1),
                   ModelCheckpoint(args.output, save_best_only=True, verbose=1)])


if __name__ == "__main__":
    main()
