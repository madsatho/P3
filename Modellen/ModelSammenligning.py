import argparse
import gc
import json
import os
import random
import time

import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms

from Modellen.DataImport import RealVsAIDataset
from Modellen import Models as M
from TrainEarlyStop import train_with_early_stopping

# "flat": modellen faar antal vaerdier i billedet (MLP), "conv": den faar antal kanaler
MODEL_REGISTRY = {
    "V1_1": (M.GraveXModelV1_1, "flat"),
    "V1_2": (M.GraveXModelV1_2, "flat"),
    "V1_3": (M.GraveXModelV1_3, "flat"),
    "V2_NoPool": (M.GraveXModelV2_NoPool, "conv"),
    "V2_Pool": (M.GraveXModelV2_Pool, "conv"),
    "V3_1": (M.GraveXModelV3_1, "conv"),
    "V3_2": (M.GraveXModelV3_2, "conv"),
    "V3_3": (M.GraveXModelV3_3, "conv"),
    "V3_4": (M.GraveXModelV3_4, "conv"),
    "V4_BN": (M.GraveXModelV4_BN, "conv"),
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=list(MODEL_REGISTRY.keys()),
                   choices=list(MODEL_REGISTRY.keys()))
    p.add_argument("--seeds", nargs="+", type=int, default=[42])
    p.add_argument("--hidden_units", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--max_epochs", type=int, default=40)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--min_delta", type=float, default=0.0)
    p.add_argument("--monitor", choices=["val_loss", "val_acc"], default="val_loss")
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--eval_test", action="store_true",
                   help="Evaluer den bedste model paa testsaettet (brug kun til den endelige model)")
    p.add_argument("--time_budget_hours", type=float, default=10.0,
                   help="Der startes ikke nye koersler efter denne tid")
    p.add_argument("--root", default=os.path.join("..", "data/my_real_vs_ai_dataset/my_real_vs_ai_dataset"))
    p.add_argument("--train_csv", default="../data/final_train_labels.csv")
    p.add_argument("--val_csv", default="../data/final_val_labels.csv")
    p.add_argument("--test_csv", default="../data/final_test_labels.csv")
    p.add_argument("--out_dir", default="resultater")
    return p.parse_args()


def check_images(dataset, name, n=50):
    """Stopper med en tydelig fejl, hvis billeder i CSV-filen ikke findes."""
    ann = dataset.annotations
    idx = set(range(min(n, len(ann))))
    idx |= set(random.Random(0).sample(range(len(ann)), min(n, len(ann))))
    for i in idx:
        filename = ann["filename"].iloc[i]
        label = int(ann["label"].iloc[i])
        sub = "real" if label == 1 else "ai_images"
        path = os.path.join(dataset.root_dir, sub, filename)
        if not os.path.exists(path):
            raise SystemExit(f"FEJL ({name}): billedet findes ikke: {path}\n"
                             f"Tjek --root ({dataset.root_dir}) og at CSV-filen passer til billedmapperne.")
    print(f"{name}: {len(ann)} billeder, stikproeve af filstier er i orden")


def adapt_classifier(model, sample):
    """
    Models.py har hardcodede stoerrelser i det sidste lineaere lag (28x28-billeder).
    Her beregnes den rigtige stoerrelse ud fra et rigtigt billede, og det sidste
    lineaere lag erstattes. Selve modellens lag er ellers uaendrede.
    """
    if not hasattr(model, "classifier"):
        return
    body = model.conv_block if hasattr(model, "conv_block") else model.layer_stack
    model.eval()
    with torch.no_grad():
        n_feat = body(sample.unsqueeze(0)).numel()
    old = model.classifier[-1]
    if old.in_features != n_feat:
        print(f"  Tilpasser lineaert lag: {old.in_features} -> {n_feat} indgange")
        model.classifier[-1] = nn.Linear(n_feat, old.out_features)


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(device)
    if device == "cpu":
        raise SystemExit("Ingen GPU fundet, koerslen afbrydes.")
    print("GPU:", torch.cuda.get_device_name(0))
    os.makedirs(args.out_dir, exist_ok=True)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5103, 0.4205, 0.3812], std=[0.2764, 0.2515, 0.2533]),
    ])

    train_set = RealVsAIDataset(args.train_csv, args.root, transform=transform)
    val_set = RealVsAIDataset(args.val_csv, args.root, transform=transform)
    test_set = RealVsAIDataset(args.test_csv, args.root, transform=transform) if args.eval_test else None

    check_images(train_set, "train")
    check_images(val_set, "val")
    if test_set is not None:
        check_images(test_set, "test")

    sample, _ = train_set[0]
    n_values, channels = sample.numel(), sample.shape[0]
    print(f"Billedform: {tuple(sample.shape)} | vaerdier: {n_values} | kanaler: {channels}")

    def make_loader(ds, shuffle):
        return DataLoader(ds, batch_size=args.batch_size, shuffle=shuffle,
                          num_workers=args.num_workers, pin_memory=True,
                          persistent_workers=True)

    train_loader = make_loader(train_set, True)
    val_loader = make_loader(val_set, False)
    test_loader = make_loader(test_set, False) if test_set is not None else None
    print(f"Batches: train {len(train_loader)} | val {len(val_loader)}")

    csv_path = os.path.join(args.out_dir, "sammenligning.csv")
    done = set()
    if os.path.exists(csv_path):
        old = pd.read_csv(csv_path)
        done = set(zip(old.model[old.status == "OK"], old.seed[old.status == "OK"]))
        print(f"Springer {len(done)} allerede faerdige koersler over")

    t0 = time.time()
    out_of_time = False

    for seed in args.seeds:
        for name in args.models:
            if (name, seed) in done:
                continue
            if (time.time() - t0) / 3600 > args.time_budget_hours:
                out_of_time = True
                break

            print(f"\n=== {name} | seed {seed} ===")
            torch.manual_seed(seed)
            cls, kind = MODEL_REGISTRY[name]
            input_shape = n_values if kind == "flat" else channels
            model = cls(input_shape=input_shape, hidden_units=args.hidden_units, output_shape=1)
            adapt_classifier(model, sample)
            model.to(device)
            n_params = sum(p.numel() for p in model.parameters())
            print(f"  Parametre: {n_params:,}")

            loss_fn = nn.BCEWithLogitsLoss()
            optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

            weights_path = os.path.join(args.out_dir, f"{name}_s{seed}_best.pth")
            start = time.time()
            result, oom = None, False
            try:
                result = train_with_early_stopping(
                    model, train_loader, val_loader, loss_fn, optimizer, device,
                    max_epochs=args.max_epochs, patience=args.patience,
                    min_delta=args.min_delta, monitor=args.monitor,
                    test_loader=test_loader, save_path=weights_path)
            except torch.cuda.OutOfMemoryError:
                oom = True

            # Oprydning uden for except-blokken, saa hukommelsen faktisk frigives
            del model, optimizer
            gc.collect()
            torch.cuda.empty_cache()

            row = {"model": name, "seed": seed, "status": "OOM" if oom else "OK",
                   "params": n_params, "hidden_units": args.hidden_units, "lr": args.lr,
                   "weight_decay": args.weight_decay, "batch_size": args.batch_size,
                   "patience": args.patience, "monitor": args.monitor,
                   "minutes": round((time.time() - start) / 60, 1)}
            if result is not None:
                row.update({"epochs_run": result["epochs_run"], "best_epoch": result["best_epoch"],
                            "best_val_loss": result["best_val_loss"], "best_val_acc": result["best_val_acc"],
                            "test_loss": result.get("test_loss"), "test_acc": result.get("test_acc")})
                with open(os.path.join(args.out_dir, f"historik_{name}_s{seed}.json"), "w") as f:
                    json.dump(result["history"], f)
            else:
                print(f"  {name}: ikke nok GPU-hukommelse, springes over")

            pd.DataFrame([row]).to_csv(csv_path, mode="a", header=not os.path.exists(csv_path), index=False)
        if out_of_time:
            break

    if out_of_time:
        print("\nTidsbudgettet er brugt. Start jobbet igen for at fortsaette med de resterende modeller.")

    if os.path.exists(csv_path):
        res = pd.read_csv(csv_path)
        cols = [c for c in ["model", "seed", "status", "params", "epochs_run", "best_epoch",
                            "best_val_loss", "best_val_acc", "minutes"] if c in res.columns]
        print("\nResultater (sorteret efter valideringsaccuracy):")
        print(res.sort_values("best_val_acc", ascending=False)[cols].to_string(index=False))


if __name__ == "__main__":
    main()