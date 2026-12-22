# Image Classification System

A Python/PyTorch project that classifies scene photographs into six categories with a CNN trained from scratch or a VGG16 model using transfer learning. FastAPI serves predictions and Streamlit provides the interactive interface.

## Dataset

The supplied dataset contains JPG images in six classes, `buildings`, `forest`, `glacier`, `mountain`, `sea`, and `street`. The preparation script reads training images from `dataset/seg_train` and test images from `dataset/seg_test/seg_test`.

Prepare a deterministic, class-stratified 85/15 training and validation split. The original test images are copied into the test split and kept separate from training:

```powershell
python training/prepare_dataset.py
```

This creates `dataset/processed/{train,val,test}/<class>/`. The split contains 11,928 training images, 2,106 validation images, and 3,000 test images across the six classes.

Training resizes the images for each model and applies the matching normalization. Both models use random horizontal flips and small rotations during training. VGG16 starts with pretrained ImageNet weights and learns a new final classification layer.

## Install

Use Python 3.10 or newer. In PowerShell, create and activate a virtual environment, then install the dependencies:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install --timeout 300 --retries 10 -r requirements.txt
```

Training uses the GPU when the installed PyTorch supports CUDA and uses the CPU otherwise. The global Python on this computer supports CUDA. The project virtual environment currently has CPU-only PyTorch, so training there will be slower. The first VGG16 training run downloads the pretrained ImageNet weights if they are not already cached.

## Train and evaluate

Train both models with one command:

```powershell
python -m training.train
```

The loop trains CNN first and VGG16 second. You can change `MODEL_NAMES`, the number of epochs, batch size, and learning rate near the top of `training/train.py`. Training saves the best validation-loss checkpoint for each model in `saved_models/`, plus epoch-by-epoch loss and accuracy data in `results/`.

Evaluate both checkpoints on the untouched test split:

```powershell
python -m training.evaluate
```

The evaluation writes per-class precision, recall, F1, test accuracy, confusion matrices, and the CNN/VGG16 accuracy comparison. Plots are saved under `results/plots/` and `results/confusion_matrices/`; the combined metrics are in `results/test_metrics.json`.

## Run the application

Open two PowerShell windows from the project folder. Start the API in the first:

```powershell
uvicorn backend.main:app --reload
```

Start Streamlit in the second:

```powershell
python -m streamlit run frontend/app.py
```

Open the Streamlit URL printed in the second window (normally `http://localhost:8501`). The backend runs at `http://localhost:8000`; its interactive API documentation is at `http://localhost:8000/docs`. You can change the backend URL in the Streamlit sidebar or set `IMAGE_CLASSIFIER_API` before starting Streamlit.

The `/predict` endpoint accepts multipart form fields `image` and `model` (`cnn` or `vgg16`). It returns the predicted class, confidence from 0 to 1, confidence as a percentage, and the top three class probabilities. Invalid images, oversized uploads, unsupported model names, and missing checkpoints receive clear API errors.

## Project layout

```text
backend/main.py            FastAPI health and prediction endpoints
frontend/app.py            Streamlit upload, prediction, and evaluation screens
models/cnn.py              CNN trained from scratch
models/vgg16.py            VGG16 transfer-learning model
training/prepare_dataset.py Dataset split preparation
training/train.py          CNN and VGG16 training
training/evaluate.py       Test metrics, confusion matrices, model comparison
dataset/                   Source dataset and generated processed splits
saved_models/              Trained model checkpoints
results/                   Metrics and evaluation plots
```
