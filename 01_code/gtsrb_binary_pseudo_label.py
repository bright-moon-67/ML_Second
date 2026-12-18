"""Train LAMDA-SSL PseudoLabel on the local two-class GTSRB dataset."""

import argparse
import csv
import hashlib
from dataclasses import dataclass
from math import ceil
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch import nn
from torchvision.transforms import RandomCrop

from LAMDA_SSL.Algorithm.Classification.PseudoLabel import PseudoLabel
from LAMDA_SSL.Dataloader.TrainDataloader import TrainDataLoader
from LAMDA_SSL.Dataloader.UnlabeledDataloader import UnlabeledDataLoader
from LAMDA_SSL.Dataset.LabeledDataset import LabeledDataset
from LAMDA_SSL.Dataset.UnlabeledDataset import UnlabeledDataset
from LAMDA_SSL.Opitimizer.Adam import Adam
from LAMDA_SSL.Sampler.RandomSampler import RandomSampler


DATASET_ROOT = (
    Path(__file__).resolve().parents[1]
    / "00_dataset"
    / "实验二-危险目标分类识别实验数据-2分类"
    / "GTSRB"
)
CLASS_IDS = (0, 23)
IMAGE_SIZE = 32
BATCH_SIZE = 32
UNLABELED_BATCH_MULTIPLIER = 2
CONFIDENCE_THRESHOLD = 0.95


@dataclass(frozen=True)
class Sample:
    path: Path
    class_id: int

    @property
    def track(self):
        return self.class_id, self.path.stem.split("_", 1)[0]


def read_samples(split_dir):
    samples = []
    for annotation in sorted(split_dir.glob("*/GT-*.csv")):
        with annotation.open(encoding="utf-8-sig", newline="") as file:
            for row in csv.DictReader(file, delimiter=";"):
                samples.append(
                    Sample(annotation.parent / row["Filename"], int(row["ClassId"]))
                )
    if {sample.class_id for sample in samples} != set(CLASS_IDS):
        raise ValueError(f"Expected classes {CLASS_IDS} in {split_dir}")
    return samples


def split_training_samples(train_samples, test_samples, labels_per_class, seed):
    test_hashes = {
        hashlib.sha256(sample.path.read_bytes()).digest() for sample in test_samples
    }
    # A matching frame identifies the entire training track as test data.
    test_tracks = {
        sample.track
        for sample in train_samples
        if hashlib.sha256(sample.path.read_bytes()).digest() in test_hashes
    }
    eligible_samples = [sample for sample in train_samples if sample.track not in test_tracks]
    rng = np.random.default_rng(seed)
    labeled_indices = set()
    for class_id in CLASS_IDS:
        class_indices = [
            index for index, sample in enumerate(eligible_samples) if sample.class_id == class_id
        ]
        if len(class_indices) < labels_per_class:
            raise ValueError(
                f"Class {class_id} has {len(class_indices)} eligible images, "
                f"but {labels_per_class} labels were requested."
            )
        labeled_indices.update(rng.choice(class_indices, size=labels_per_class, replace=False))

    labeled, unlabeled = [], []
    for index, sample in enumerate(eligible_samples):
        if index in labeled_indices:
            labeled.append(sample)
        else:
            unlabeled.append(sample)
    if not unlabeled:
        raise ValueError("The label budget must leave some training images unlabeled.")
    return labeled, unlabeled, len(train_samples) - len(eligible_samples)


def load_images(samples):
    images = []
    for sample in samples:
        with Image.open(sample.path) as image:
            resized = image.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)
            images.append(np.asarray(resized))
    return torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).float().div_(127.5).sub_(1)


def make_model(epochs, unlabeled_count, device):
    steps_per_epoch = ceil(unlabeled_count / (BATCH_SIZE * UNLABELED_BATCH_MULTIPLIER))
    network = nn.Sequential(
        nn.Conv2d(3, 24, kernel_size=3, padding=1),
        nn.BatchNorm2d(24),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(24, 48, kernel_size=3, padding=1),
        nn.BatchNorm2d(48),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(48, 64, kernel_size=3, padding=1),
        nn.BatchNorm2d(64),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(4),
        nn.Flatten(),
        nn.Linear(64 * 4 * 4, len(CLASS_IDS)),
    )
    return PseudoLabel(
        threshold=CONFIDENCE_THRESHOLD,
        lambda_u=1.0,
        warmup=0.4,
        mu=UNLABELED_BATCH_MULTIPLIER,
        epoch=epochs,
        num_it_epoch=steps_per_epoch,
        device=device,
        network=network,
        optimizer=Adam(lr=0.001),
        scheduler=None,
        augmentation=None,
        labeled_dataset=LabeledDataset(
            transform=RandomCrop(IMAGE_SIZE, padding=2, padding_mode="reflect")
        ),
        unlabeled_dataset=UnlabeledDataset(),
        test_dataset=UnlabeledDataset(),
        train_dataloader=TrainDataLoader(batch_size=BATCH_SIZE, drop_last=False),
        train_sampler={
            "labeled": RandomSampler(replacement=True, num_samples=BATCH_SIZE * steps_per_epoch),
            "unlabeled": RandomSampler(),
        },
        test_dataloader=UnlabeledDataLoader(batch_size=64, drop_last=False),
        evaluation=None,
    )


def save_predictions(output_path, samples, predictions, scores):
    with output_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["test_image", "true_class_id", "predicted_class_id", "confidence"])
        for sample, prediction, score in zip(samples, predictions, scores):
            image_path = sample.path.relative_to(DATASET_ROOT / "Test").as_posix()
            writer.writerow([image_path, sample.class_id, CLASS_IDS[prediction], f"{score:.6f}"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels-per-class", type=int, default=30)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--predictions", type=Path, help="Write per-image test predictions to CSV.")
    args = parser.parse_args()
    if args.labels_per_class < 1 or args.epochs < 1 or args.seed < 0:
        parser.error("labels-per-class and epochs must be positive, and seed must be nonnegative")

    torch.manual_seed(args.seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    test_samples = read_samples(DATASET_ROOT / "Test")
    labeled, unlabeled, excluded = split_training_samples(
        read_samples(DATASET_ROOT / "Train"), test_samples, args.labels_per_class, args.seed
    )
    print(
        f"Device: {device}, seed: {args.seed}, labels per class: {args.labels_per_class}, "
        f"epochs: {args.epochs}\n"
        f"Excluded {excluded} training images from tracks shared with Test\n"
        f"Labeled: {len(labeled)}, unlabeled: {len(unlabeled)}, test: {len(test_samples)}",
        flush=True,
    )

    model = make_model(args.epochs, len(unlabeled), device)
    labeled_y = torch.tensor([CLASS_IDS.index(sample.class_id) for sample in labeled])
    model.fit(X=load_images(labeled), y=labeled_y, unlabeled_X=load_images(unlabeled))

    test_y = [CLASS_IDS.index(sample.class_id) for sample in test_samples]
    predictions = model.predict(load_images(test_samples))
    print(f"Training updates: {model.it_total}")
    print(f"Accuracy: {accuracy_score(test_y, predictions):.2%}")
    print(f"Macro F1: {f1_score(test_y, predictions, average='macro'):.4f}")
    print(f"Confusion matrix (true rows, predicted columns, class order {CLASS_IDS}):")
    print(confusion_matrix(test_y, predictions, labels=range(len(CLASS_IDS))))
    if args.predictions:
        save_predictions(args.predictions, test_samples, predictions, model.y_score.max(axis=1))


if __name__ == "__main__":
    main()
