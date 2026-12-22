"""Train CNN and VGG16 on the prepared scene images."""
#sssssssssssss
import json

import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

from models import build_model
from training.common import (
    CHECKPOINT_FOLDER,
    DATA_FOLDER,
    DEVICE,
    NUMBER_OF_CLASSES,
    RESULTS_FOLDER,
    image_transform,
)


MODEL_NAMES = ["cnn", "vgg16"]
NUMBER_OF_EPOCHS = 10
BATCH_SIZE = 32
LEARNING_RATE = 0.001


def run_epoch(model, loader, loss_function, optimizer=None):
    # An optimizer is only used for training.
    training = optimizer is not None
    model.train(training)
    total_loss = 0
    correct = 0
    total = 0

    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            if training:
                optimizer.zero_grad()

            outputs = model(images)
            loss = loss_function(outputs, labels)

            if training:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * labels.size(0)
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)

    return total_loss / total, 100 * correct / total


def save_history_plot(history, model_name):
    plots_folder = RESULTS_FOLDER / "plots"
    plots_folder.mkdir(parents=True, exist_ok=True)
    epochs = range(1, NUMBER_OF_EPOCHS + 1)

    figure, charts = plt.subplots(1, 2, figsize=(11, 4))
    charts[0].plot(epochs, history["train_loss"], label="Training")
    charts[0].plot(epochs, history["val_loss"], label="Validation")
    charts[0].set_title("Loss")
    charts[0].set_xlabel("Epoch")
    charts[0].legend()

    charts[1].plot(epochs, history["train_accuracy"], label="Training")
    charts[1].plot(epochs, history["val_accuracy"], label="Validation")
    charts[1].set_title("Accuracy (%)")
    charts[1].set_xlabel("Epoch")
    charts[1].legend()

    figure.suptitle(model_name.upper())
    figure.tight_layout()
    figure.savefig(plots_folder / (model_name + "_training.png"))
    plt.close(figure)


def train_model(model_name):
    # Load the same folders with the image size used by this model.
    train_data = ImageFolder(DATA_FOLDER / "train", transform=image_transform(model_name, training=True))
    val_data = ImageFolder(DATA_FOLDER / "val", transform=image_transform(model_name))
    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=BATCH_SIZE)

    # CNN starts with new weights. VGG16 starts with ImageNet weights.
    model = build_model(model_name, NUMBER_OF_CLASSES, pretrained=(model_name == "vgg16"))
    model = model.to(DEVICE)
    loss_function = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.0001)

    history = {"train_loss": [], "val_loss": [], "train_accuracy": [], "val_accuracy": []}
    best_val_loss = float("inf")
    CHECKPOINT_FOLDER.mkdir(parents=True, exist_ok=True)
    RESULTS_FOLDER.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, NUMBER_OF_EPOCHS + 1):
        train_loss, train_accuracy = run_epoch(model, train_loader, loss_function, optimizer)
        val_loss, val_accuracy = run_epoch(model, val_loader, loss_function)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_accuracy"].append(train_accuracy)
        history["val_accuracy"].append(val_accuracy)
        print(model_name, "epoch", epoch, "train accuracy", round(train_accuracy, 2), "val accuracy", round(val_accuracy, 2))

        # Save the model whenever its validation loss improves.
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            checkpoint = {
                "model_name": model_name,
                "class_to_idx": train_data.class_to_idx,
                "state_dict": model.state_dict(),
                "input_size": 128 if model_name == "cnn" else 224,
            }
            torch.save(checkpoint, CHECKPOINT_FOLDER / (model_name + ".pth"))

    history["model"] = model_name
    history["epochs"] = NUMBER_OF_EPOCHS
    history["best_validation_loss"] = best_val_loss
    history["best_validation_accuracy"] = max(history["val_accuracy"])
    with open(RESULTS_FOLDER / (model_name + "_history.json"), "w", encoding="utf-8") as file:
        json.dump(history, file, indent=2)
    save_history_plot(history, model_name)


def main():
    torch.manual_seed(42)
    for model_name in MODEL_NAMES:
        print("\nTraining", model_name.upper(), "on", DEVICE)
        train_model(model_name)


if __name__ == "__main__":
    main()
