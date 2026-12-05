"""Fine-tune a pre-trained CNN to recognise 38 plant diseases.

Examples:
    python -m plantdx.train --name lab_only --epochs 4
    python -m plantdx.train --name field_ready --epochs 4 --strong-aug --with-field
"""

import argparse
import json
import random
import time

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader

from plantdx.config import MODELS_DIR, REPORTS_DIR, SEED, get_device
from plantdx.dataset import LeafDataset, load_classes, load_manifest
from plantdx.model import build_model, eval_transforms, train_transforms


def set_seed(seed: int) -> None:
    """Make runs repeatable (same shuffling, same random augmentations)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def accuracy(model, loader, device) -> float:
    """Share of images whose top prediction is the right class."""
    model.eval()
    correct = total = 0
    for images, targets in loader:
        preds = model(images.to(device)).argmax(dim=1).cpu()
        correct += (preds == targets).sum().item()
        total += len(targets)
    return correct / total


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True, help="run name, used for the saved files")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--strong-aug", action="store_true", help="use outdoor-style augmentation")
    parser.add_argument("--with-field", action="store_true",
                        help="also train on PlantDoc field-photo crops (train split only)")
    parser.add_argument("--per-class", type=int, default=250,
                        help="lab photos per class (0 = all 38k; slow on a laptop GPU)")
    parser.add_argument("--field-repeat", type=int, default=1,
                        help="show each field image this many times per epoch (there are few of them)")
    parser.add_argument("--limit", type=int, default=0, help="use only N training images (quick test)")
    args = parser.parse_args()

    set_seed(SEED)
    device = get_device()
    classes = load_classes()
    print(f"Device: {device} | classes: {len(classes)}")

    # ---- Data -------------------------------------------------------------
    train_df = load_manifest("plantvillage", "train")
    val_df = load_manifest("plantvillage", "val")
    if args.per_class:
        # Lab photos are very repetitive, so a few hundred per class is plenty
        # and makes each epoch ~4x faster.
        train_df = train_df.groupby("label").sample(frac=1, random_state=SEED) \
                           .groupby("label").head(args.per_class)
    if args.limit:
        train_df = train_df.sample(args.limit, random_state=SEED)
        val_df = val_df.sample(min(args.limit, len(val_df)), random_state=SEED)

    tf = train_transforms(strong=args.strong_aug)
    parts = [LeafDataset(train_df, classes, tf)]
    if args.with_field:
        field_df = load_manifest("plantdoc", "train")
        # Optionally repeat field photos so the model pays more attention to them.
        parts += [LeafDataset(field_df, classes, tf)] * args.field_repeat
        print(f"Adding {len(field_df)} field crops x{args.field_repeat}")
    train_ds = ConcatDataset(parts)

    loader_kw = {"batch_size": args.batch_size, "num_workers": 6, "persistent_workers": True}
    train_loader = DataLoader(train_ds, shuffle=True, drop_last=True, **loader_kw)
    val_loader = DataLoader(LeafDataset(val_df, classes, eval_transforms()), **loader_kw)
    print(f"Train images per epoch: {len(train_ds)} | validation images: {len(val_df)}")

    # ---- Model, loss, optimiser ------------------------------------------
    model = build_model(len(classes)).to(device)
    # Label smoothing: don't push the model to be 100% sure, which helps it
    # stay calibrated on unfamiliar (field) photos.
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    steps = args.epochs * len(train_loader)
    # Learning rate warms up for 5% of training, then smoothly decays (cosine).
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr,
                                                    total_steps=steps, pct_start=0.05)

    # ---- Training loop ----------------------------------------------------
    MODELS_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        start, running_loss = time.time(), 0.0
        for step, (images, targets) in enumerate(train_loader, 1):
            images, targets = images.to(device), targets.to(device)
            loss = loss_fn(model(images), targets)
            optimizer.zero_grad()
            loss.backward()      # compute how each weight should change
            optimizer.step()     # change the weights a little bit
            scheduler.step()
            running_loss += loss.item()
            if step % 100 == 0:
                rate = step * args.batch_size / (time.time() - start)
                print(f"  epoch {epoch} step {step}/{len(train_loader)} "
                      f"loss {running_loss / step:.3f} ({rate:.0f} img/s)", flush=True)

        val_acc = accuracy(model, val_loader, device)
        history.append({"epoch": epoch, "train_loss": running_loss / len(train_loader),
                        "val_acc": val_acc, "minutes": (time.time() - start) / 60})
        print(f"Epoch {epoch}: val accuracy {val_acc:.4f} ({history[-1]['minutes']:.1f} min)")

    # We keep the model from the last epoch: the learning rate has decayed to
    # ~0 by then, so it is the most "settled" one. (Picking the best epoch on
    # the lab validation set would bias us towards lab photos.)
    torch.save({"state_dict": model.state_dict(), "classes": classes, "args": vars(args)},
               MODELS_DIR / f"{args.name}.pt")
    (REPORTS_DIR / f"history_{args.name}.json").write_text(json.dumps(history, indent=2))
    print(f"Final val accuracy: {val_acc:.4f} -> saved models/{args.name}.pt")


if __name__ == "__main__":
    main()
