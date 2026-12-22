"""Evaluate CNN and VGG16 on the test images."""

import json

import matplotlib.pyplot as plt
import torch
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
TEST_BATCH_SIZE = 32


def save_confusion_matrix(matrix, classes, model_name):
    folder = RESULTS_FOLDER / "confusion_matrices"
    folder.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 7))
    plt.imshow(matrix, cmap="Blues")
    plt.colorbar()
    plt.xticks(range(NUMBER_OF_CLASSES), classes, rotation=35, ha="right")
    plt.yticks(range(NUMBER_OF_CLASSES), classes)
    plt.xlabel("Predicted class")
    plt.ylabel("Correct class")
    plt.title(model_name.upper() + " test confusion matrix")
    for row in range(NUMBER_OF_CLASSES):
        for column in range(NUMBER_OF_CLASSES):
            plt.text(column, row, str(matrix[row][column]), ha="center", va="center")
    plt.tight_layout()
    plt.savefig(folder / (model_name + "_test.png"))
    plt.close()


def evaluate_model(model_name):
    test_data = ImageFolder(DATA_FOLDER / "test", transform=image_transform(model_name))
    test_loader = DataLoader(test_data, batch_size=TEST_BATCH_SIZE)
    checkpoint = torch.load(CHECKPOINT_FOLDER / (model_name + ".pth"), map_location=DEVICE, weights_only=True)
    model = build_model(model_name, NUMBER_OF_CLASSES, pretrained=False).to(DEVICE)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    # Each row is the correct class and each column is the predicted class.
    matrix = [[0] * NUMBER_OF_CLASSES for _ in range(NUMBER_OF_CLASSES)]
    correct = 0
    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images.to(DEVICE))
            predictions = outputs.argmax(dim=1).cpu()
            for label, prediction in zip(labels, predictions):
                actual = label.item()
                predicted = prediction.item()
                matrix[actual][predicted] += 1
                if actual == predicted:
                    correct += 1

    accuracy = correct / len(test_data)
    class_metrics = {}
    for index, class_name in enumerate(test_data.classes):
        true_positive = matrix[index][index]
        support = sum(matrix[index])
        predicted_count = sum(row[index] for row in matrix)
        precision = true_positive / predicted_count if predicted_count else 0
        recall = true_positive / support if support else 0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
        class_metrics[class_name] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1_score": round(f1, 4),
            "support": support,
        }

    save_confusion_matrix(matrix, test_data.classes, model_name)
    print(model_name.upper(), "test accuracy:", round(accuracy * 100, 2), "%")
    return {
        "model": model_name,
        "test_accuracy": round(accuracy, 4),
        "test_accuracy_percent": round(accuracy * 100, 2),
        "test_samples": len(test_data),
        "classes": test_data.classes,
        "class_metrics": class_metrics,
        "confusion_matrix": matrix,
    }


def save_comparison(results):
    folder = RESULTS_FOLDER / "plots"
    folder.mkdir(parents=True, exist_ok=True)
    accuracies = [results[name]["test_accuracy_percent"] for name in MODEL_NAMES]
    plt.figure(figsize=(6, 4))
    bars = plt.bar(["CNN", "VGG16"], accuracies)
    plt.bar_label(bars, fmt="%.2f%%")
    plt.ylim(0, 100)
    plt.ylabel("Test accuracy (%)")
    plt.title("CNN vs VGG16")
    plt.tight_layout()
    plt.savefig(folder / "model_comparison.png")
    plt.close()


def main():
    results = {}
    for model_name in MODEL_NAMES:
        results[model_name] = evaluate_model(model_name)

    RESULTS_FOLDER.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_FOLDER / "test_metrics.json", "w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)
    save_comparison(results)


if __name__ == "__main__":
    main()
