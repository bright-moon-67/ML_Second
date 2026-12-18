"""Supervised CNN baseline for the two-class GTSRB experiment.

Training loop adapted from the PyTorch optimization tutorial.
https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html
"""

import argparse
import sys
from pathlib import Path

import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader, RandomSampler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gtsrb_binary_pseudo_label import (
    BATCH_SIZE,
    CLASS_IDS,
    DATASET_ROOT,
    load_images,
    make_model,
    read_samples,
    save_predictions,
    split_training_samples,
)
from LAMDA_SSL.utils import EMA


def train_cnn(settings, samples, device):
    network = settings.network.to(device)
    labels = torch.tensor([CLASS_IDS.index(sample.class_id) for sample in samples])
    dataset = settings.labeled_dataset.init_dataset(load_images(samples), labels)
    sampler = RandomSampler(
        dataset, replacement=True, num_samples=BATCH_SIZE * settings.num_it_epoch
    )
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, sampler=sampler)

    # Match the parameter groups and evaluation weights used by LAMDA-SSL.
    decay_parameters, other_parameters = [], []
    for name, parameter in network.named_parameters():
        group = other_parameters if "bias" in name or "bn" in name else decay_parameters
        group.append(parameter)
    optimizer = torch.optim.Adam(
        [
            {"params": decay_parameters, "weight_decay": settings.weight_decay},
            {"params": other_parameters},
        ],
        lr=settings.optimizer.lr,
    )
    loss_fn = nn.CrossEntropyLoss()
    ema = EMA(network, decay=settings.ema_decay)
    ema.register()

    network.train()
    for _ in range(settings.epoch):
        for _, images, targets in loader:
            optimizer.zero_grad()
            loss = loss_fn(network(images.to(device)), targets.to(device))
            loss.backward()
            optimizer.step()
            ema.update()

    ema.apply_shadow()
    return network.eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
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
    settings = make_model(args.epochs, len(unlabeled), device)
    print(
        f"Device: {device}, seed: {args.seed}, labels per class: {args.labels_per_class}, "
        f"epochs: {args.epochs}\n"
        f"Excluded shared-track images: {excluded}, labeled: {len(labeled)}, test: {len(test)}",
        flush=True,
    )
    network = train_cnn(settings, labeled, device)

    with torch.no_grad():
        scores = torch.cat([
            network(batch.to(device)).softmax(dim=1).cpu()
            for batch in load_images(test).split(64)
        ])
    confidence, predictions = scores.max(dim=1)
    predictions = predictions.numpy()
    targets = [CLASS_IDS.index(sample.class_id) for sample in test]
    print(f"Training updates: {args.epochs * settings.num_it_epoch}")
    print(f"Accuracy: {accuracy_score(targets, predictions):.2%}")
    print(f"Macro F1: {f1_score(targets, predictions, average='macro'):.4f}")
    print(f"Confusion matrix (true rows, predicted columns, class order {CLASS_IDS}):")
    print(confusion_matrix(targets, predictions, labels=range(len(CLASS_IDS))))
    if args.predictions:
        save_predictions(args.predictions, test, predictions, confidence.numpy())


if __name__ == "__main__":
    main()
