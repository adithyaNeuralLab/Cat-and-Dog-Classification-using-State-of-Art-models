# Cat and Dog Classification Using State-of-the-Art CNN Models

Deep learning image classification notebook (`catsvsdog(FINAL_4) (1).ipynb`) comparing five pretrained TensorFlow/Keras convolutional neural network (CNN) architectures via transfer learning on the Kaggle Dogs vs. Cats dataset.

## Overview

The notebook downloads the Kaggle `salader/dogs-vs-cats` dataset, applies image preprocessing and data augmentation (`ImageDataGenerator` with rescaling, zoom, shear, and horizontal flip on `227x227` RGB images), freezes ImageNet-pretrained backbones, trains custom classification heads, saves `.h5` models, and evaluates performance using accuracy/loss curves, classification reports, and confusion matrices.

## Architectures Compared

- **VGG16**
- **ResNet101**
- **Xception**
- **MobileNet**
- **EfficientNetB3**

## Tech Stack

- Python
- Jupyter Notebook / Google Colab
- TensorFlow & Keras (`tensorflow.keras.applications`, `ImageDataGenerator`)
- `scikit-learn` (classification report, confusion matrix)
- `matplotlib`, `seaborn`, `opencv-python` (`cv2`), `numpy`

## Usage

1. Open `catsvsdog(FINAL_4) (1).ipynb` in Google Colab or Jupyter Notebook.
2. Upload your Kaggle API credentials (`kaggle.json`) if downloading `salader/dogs-vs-cats` directly in Colab, or point `train_path` and `test_path` to your local dataset directories.
3. Run the cells sequentially to train, save, and evaluate each transfer-learning model.

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
