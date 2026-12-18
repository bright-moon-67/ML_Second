"""Train LAMDA-SSL FlexMatch on the local two-class GTSRB dataset."""

import argparse
import sys
from pathlib import Path

import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch import nn
from torchvision.transforms import Compose, InterpolationMode, RandomAffine, RandomErasing

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gtsrb_binary_pseudo_label import (
    CLASS_IDS,
    DATASET_ROOT,
    load_images,
    make_model,
    read_samples,
    save_predictions,
    split_training_samples,
)
from LAMDA_SSL.Algorithm.Classification.FlexMatch import FlexMatch
from LAMDA_SSL.Dataset.LabeledDataset import LabeledDataset
from LAMDA_SSL.Dataset.UnlabeledDataset import UnlabeledDataset


def make_flexmatch(epochs, unlabeled_count, device):
    settings = make_model(epochs, unlabeled_count, device)
    weak = settings.labeled_dataset.transform
    strong = Compose([
        weak,
        RandomAffine(
            degrees=12, translate=(0.08, 0.08), interpolation=InterpolationMode.BILINEAR
        ),
        RandomErasing(p=0.5, scale=(0.02, 0.12)),
    ])
    return FlexMatch(
        num_classes=len(CLASS_IDS),
        threshold=settings.threshold,
        lambda_u=settings.lambda_u,
        threshold_warmup=True,
        mu=settings.mu,
        epoch=epochs,
        num_it_epoch=settings.num_it_epoch,
        # LAMDA-SSL's FlexMatch overrides start_fit without deriving num_it_total.
        num_it_total=epochs * settings.num_it_epoch,
        device=device,
        network=settings.network,
        optimizer=settings.optimizer,
        scheduler=settings.scheduler,
        weight_decay=settings.weight_decay,
        ema_decay=settings.ema_decay,
        # FlexMatch prepends the training augmentations to these transforms.
        labeled_dataset=LabeledDataset(transform=nn.Identity()),
        unlabeled_dataset=UnlabeledDataset(transform=nn.Identity()),
        test_dataset=settings.test_dataset,
        train_dataloader=settings.train_dataloader,
        train_sampler=settings.train_sampler,
        test_dataloader=settings.test_dataloader,
        augmentation={"weak_augmentation": weak, "strong_augmentation": strong},
        evaluation=None,
    )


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
    test = read_samples(DATASET_ROOT / "Test")
    labeled, unlabeled, excluded = split_training_samples(
        read_samples(DATASET_ROOT / "Train"), test, args.labels_per_class, args.seed
    )
    print(
        f"Device: {device}, seed: {args.seed}, labels per class: {args.labels_per_class}, "
        f"epochs: {args.epochs}\n"
        f"Excluded shared-track images: {excluded}, labeled: {len(labeled)}, "
        f"unlabeled: {len(unlabeled)}, test: {len(test)}",
        flush=True,
    )

    model = make_flexmatch(args.epochs, len(unlabeled), device)
    labeled_y = torch.tensor([CLASS_IDS.index(sample.class_id) for sample in labeled])
    model.fit(X=load_images(labeled), y=labeled_y, unlabeled_X=load_images(unlabeled))
    predictions = model.predict(load_images(test))
    targets = [CLASS_IDS.index(sample.class_id) for sample in test]
    print(f"Training updates: {model.it_total}")
    print(f"Accuracy: {accuracy_score(targets, predictions):.2%}")
    print(f"Macro F1: {f1_score(targets, predictions, average='macro'):.4f}")
    print(f"Confusion matrix (true rows, predicted columns, class order {CLASS_IDS}):")
    print(confusion_matrix(targets, predictions, labels=range(len(CLASS_IDS))))
    if args.predictions:
        save_predictions(args.predictions, test, predictions, model.y_score.max(axis=1))


if __name__ == "__main__":
    main()
