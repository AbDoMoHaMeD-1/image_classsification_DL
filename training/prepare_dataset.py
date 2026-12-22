"""Copy the six scene classes into train, validation, and test folders."""

from pathlib import Path
import random
import shutil


PROJECT_FOLDER = Path(__file__).resolve().parents[1]
DATASET_FOLDER = PROJECT_FOLDER / "dataset"
TRAIN_FOLDER = DATASET_FOLDER / "seg_train"
TEST_FOLDER = DATASET_FOLDER / "seg_test" / "seg_test"
OUTPUT_FOLDER = DATASET_FOLDER / "processed"

CLASSES = ["buildings", "forest", "glacier", "mountain", "sea", "street"]
VALIDATION_RATIO = 0.15
RANDOM_SEED = 42


def main():
    random.seed(RANDOM_SEED)

    for class_name in CLASSES:
        # Create the three folders for this class.
        train_output = OUTPUT_FOLDER / "train" / class_name
        val_output = OUTPUT_FOLDER / "val" / class_name
        test_output = OUTPUT_FOLDER / "test" / class_name
        train_output.mkdir(parents=True, exist_ok=True)
        val_output.mkdir(parents=True, exist_ok=True)
        test_output.mkdir(parents=True, exist_ok=True)

        # Shuffle the JPG files and take 15% for validation.
        images = sorted((TRAIN_FOLDER / class_name).glob("*.jpg"))
        random.shuffle(images)
        val_count = round(len(images) * VALIDATION_RATIO)

        for image in images[:val_count]:
            shutil.copy(image, val_output / image.name)

        for image in images[val_count:]:
            shutil.copy(image, train_output / image.name)

        # The original test images stay in the test split.
        for image in (TEST_FOLDER / class_name).glob("*.jpg"):
            shutil.copy(image, test_output / image.name)

        print("Prepared", class_name)

    print("Dataset saved to", OUTPUT_FOLDER)


if __name__ == "__main__":
    main()
