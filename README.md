# AgroSight: Crop Disease Detection

AgroSight identifies 38 plant health classes from leaf photos. It reached **95.2% accuracy** on held-out PlantVillage images. I built it as an individual B.Tech project at SRM Institute of Science and Technology.

![Training history](results/training_history.png)

## How it works

The model has two branches, joined before the final classifier:

| Branch | Input | Network |
|---|---|---|
| Leaf | 224 x 224 RGB photo | MobileNetV2 pretrained on ImageNet (frozen), plus a dense layer |
| Satellite | 64 x 64 patch with red, green, blue and near-infrared bands | Small CNN |

- **Data:** 54,305 PlantVillage images, with a stratified 80/10/10 train, validation and test split
- **Training:** up to 15 epochs with image augmentation, early stopping and learning-rate reduction

## Results

| Test images | Accuracy | Weighted F1 |
|---|---|---|
| 5,376 (original report, full batches only) | 95.2% | 0.952 |
| 5,431 (whole test set, using `evaluate.py`) | 95.1% | 0.951 |

The weakest classes were corn gray leaf spot, often confused with northern leaf blight, and tomato early blight. See the [per-class report](results/classification_report.txt) and [confusion matrix](results/confusion_matrix.png).

## Does the satellite branch help?

Not with this data. PlantVillage photos have no location, so each leaf is paired with a random satellite patch. I tested the trained model with different satellite inputs:

| Satellite input | Accuracy |
|---|---|
| Random real Sentinel-2 patches | 95.1% |
| Random noise | 95.1% |
| All zeros | 94.8% |

The accuracy comes from the leaf branch. The satellite branch shows how the two inputs can be combined, but testing its value needs leaf photos and satellite images from the same fields.

## Limitations

- PlantVillage photos were taken in controlled conditions. Expect lower accuracy on real field photos.
- The model only knows these 38 classes and will always choose one of them.

## Run it

Tested with Python 3.13 on Windows, using the CPU.

```
pip install -r requirements.txt
```

Download the [PlantVillage dataset](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset) and use its `color` folder.

```
python evaluate.py --data path/to/color
python train.py --data path/to/color
python vari.py field_photo.jpg
```

`evaluate.py` and `train.py` use random noise as the satellite input unless you pass `--satellite` with a folder of Sentinel-2 patches. I used patches from the [Beyond Visible Spectrum: AI for Agriculture 2024](https://www.kaggle.com/competitions/beyond-visible-spectrum-ai-for-agriculture-2024p2) competition.

`vari.py` is a separate tool that maps vegetation in an ordinary photo using the VARI index. It doesn't use the model.

## Files

| File | Purpose |
|---|---|
| `agrosight.py` | Data loading, splitting and model definition |
| `train.py` | Training |
| `evaluate.py` | Test accuracy and satellite input comparison |
| `vari.py` | Vegetation heatmap |
| `models/` | Trained model |
| `results/` | Charts and per-class report |
