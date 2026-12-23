"""Evaluate a saved model. Example: python evaluate.py --data path/to/plantvillage/color"""
import argparse
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import tensorflow as tf
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, f1_score

import agrosight as ag


def read_leaf(path):
    """Decode with Pillow, the same way the training pipeline does."""
    with Image.open(path) as image:
        image = image.convert("RGB").resize(
            (ag.IMAGE_SIZE, ag.IMAGE_SIZE), Image.Resampling.NEAREST)
        return np.asarray(image, dtype=np.float32) / 255.0


def leaf_features(leaf_model, paths):
    features = []
    with ThreadPoolExecutor() as pool:
        for start in range(0, len(paths), ag.BATCH_SIZE):
            batch = np.stack(list(pool.map(read_leaf, paths[start:start + ag.BATCH_SIZE])))
            features.append(leaf_model.predict_on_batch(batch))
    return np.concatenate(features)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="PlantVillage 'color' folder")
    parser.add_argument("--satellite", help="folder of Sentinel-2 patches")
    parser.add_argument("--model", default="models/agrosight_best_model.keras")
    parser.add_argument("--report", help="save the per-class report to this file")
    args = parser.parse_args()

    df = ag.load_dataframe(args.data)
    classes = sorted(df["label"].unique())
    _, _, test_df = ag.split_dataframe(df)
    truth = test_df["label"].map({name: i for i, name in enumerate(classes)}).to_numpy()
    model = tf.keras.models.load_model(args.model, compile=False)
    if model.output_shape[-1] != len(classes):
        raise SystemExit(f"Model has {model.output_shape[-1]} classes, dataset has {len(classes)}")

    # Run the slow leaf branch once, then reuse it for each satellite input.
    leaf = tf.keras.Model(model.inputs[0], model.get_layer("leaf_dropout").output)
    features = leaf_features(leaf, test_df["imagepaths"].tolist())
    sat = tf.keras.Model(model.inputs[1], model.get_layer("sat_dense").output)

    def predict(patches_in):
        x = np.concatenate([features, sat.predict(patches_in, batch_size=256, verbose=0)], axis=1)
        for name in ("fusion_dense", "prediction"):
            x = model.get_layer(name)(x)
        return np.argmax(np.array(x), axis=1)

    count, rng = len(test_df), np.random.default_rng(ag.SEED)
    inputs = {}
    if args.satellite:
        inputs["random real patches"] = ag.sample_satellite(
            ag.load_satellite_patches(args.satellite), count, rng)
    inputs["random noise"] = ag.sample_satellite(None, count, rng)
    inputs["all zeros"] = np.zeros_like(inputs["random noise"])

    print(f"\nTest images: {count}")
    for i, (name, values) in enumerate(inputs.items()):
        predicted = predict(values)
        full = count // ag.BATCH_SIZE * ag.BATCH_SIZE  # original report used full batches only
        print(f"Satellite input: {name:20s} accuracy {accuracy_score(truth, predicted):.4f}"
              f"  (first {full}: {accuracy_score(truth[:full], predicted[:full]):.4f})"
              f"  weighted F1 {f1_score(truth, predicted, average='weighted'):.4f}")
        if i == 0 and args.report:
            with open(args.report, "w", encoding="utf-8") as f:
                f.write(classification_report(truth, predicted, target_names=classes, digits=4))


if __name__ == "__main__":
    main()
