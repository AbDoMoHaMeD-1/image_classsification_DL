# Training guide

This folder contains three programs. Run them from the project folder (`D:\image_classsification`) in this order.

## 1. Prepare the image folders

```powershell
python -m training.prepare_dataset
```

The program reads JPG images from `dataset/seg_train` and `dataset/seg_test/seg_test`. For each of the six classes, it puts 85% of the training images into `train` and 15% into `val`. It copies the original test images into `test`.

## 2. Train both models

Run the training program once:

```powershell
python -m training.train
```

The loop in `training/train.py` trains `cnn` first and `vgg16` second. Each model is saved before the next one starts. To train only one model, remove the other name from `MODEL_NAMES` near the top of the file.

You can change `NUMBER_OF_EPOCHS`, `BATCH_SIZE`, and `LEARNING_RATE` at the top of `training/train.py`. Both models use these values. Training uses the GPU when PyTorch supports CUDA and the CPU otherwise.

An **epoch** is one pass through all training images. A **batch** is a smaller group of images processed together. The model adjusts its weights to lower the **loss**, which measures how wrong its predictions are. The validation images measure progress during training but are not used to adjust the model.

The CNN learns all of its weights. VGG16 begins with weights learned from ImageNet and learns a new final layer for the scene classes. The program saves whichever epoch has the lowest validation loss.

The trained files go in `saved_models`. Training loss and accuracy are saved as JSON and plots in `results`.

## 3. Evaluate and compare

```powershell
python -m training.evaluate
```

This program uses the test images, which were held aside during training. **Accuracy** is the percentage of images classified correctly. The **confusion matrix** counts the correct and incorrect predictions for each class. The program also calculates precision, recall, and F1 for each class.

The results go in `results/test_metrics.json`, `results/confusion_matrices`, and `results/plots`.

## Useful settings

The settings are written near the top of each Python file. For example, set `NUMBER_OF_EPOCHS = 5` and `BATCH_SIZE = 32` in `training/train.py`, then run:

```powershell
python -m training.train
```

If the GPU runs out of memory, try a smaller batch size, such as `BATCH_SIZE = 8`.
