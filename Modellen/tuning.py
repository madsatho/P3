import gc
import os

import optuna
import torch
print(torch.__version__, torch.cuda.is_available())
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import transforms

from Modellen.DataImport import RealVsAIDataset, image_dimensions
from Modellen.Models import GraveXModelV4

# ---------------- Indstillinger ----------------
device = "cuda" if torch.cuda.is_available() else "cpu"
root = os.path.join("..", "data", "my_real_vs_ai_dataset", "my_real_vs_ai_dataset")
TRAIN_CSV = "../data/new_train_labels.csv"

SEED = 42            # Fast seed: samme valideringssplit i alle forsoeg
VAL_FRACTION = 0.10  # Andel af traeningssaettet der bruges til validering
TUNE_FRACTION = 1.0  # Saet fx til 0.3 for at tune paa en delmaengde (hurtigere)
TUNE_EPOCHS = 5      # Epochs pr. forsoeg
N_TRIALS = 30        # Antal forsoeg (laegges oven i eksisterende forsoeg i databasen)
NUM_WORKERS = 4

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


# ---------------- Data ----------------
def make_splits(dataset):
    """Deler traeningssaettet i train/val med fast seed. Testsaettet roeres ikke."""
    g = torch.Generator().manual_seed(SEED)
    perm = torch.randperm(len(dataset), generator=g).tolist()
    n_val = int(len(perm) * VAL_FRACTION)
    val_idx, train_idx = perm[:n_val], perm[n_val:]

    if TUNE_FRACTION < 1.0:
        train_idx = train_idx[: int(len(train_idx) * TUNE_FRACTION)]
        val_idx = val_idx[: max(1, int(len(val_idx) * TUNE_FRACTION))]

    return Subset(dataset, train_idx), Subset(dataset, val_idx)


# ---------------- Traening og evaluering ----------------
def train_one_epoch(model, loader, loss_fn, optimizer):
    model.train()
    total_loss = 0.0
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        logits = model(X).squeeze(1)
        loss = loss_fn(logits, y.float())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


def evaluate(model, loader, loss_fn):
    """Accuracy og loss vaegtet efter antal billeder (ikke gennemsnit af batches)."""
    model.eval()
    total_loss, correct, n = 0.0, 0, 0
    with torch.inference_mode():
        for X, y in loader:
            X, y = X.to(device), y.to(device)
            logits = model(X).squeeze(1)
            total_loss += loss_fn(logits, y.float()).item() * len(y)
            correct += ((torch.sigmoid(logits) > 0.5).long() == y).sum().item()
            n += len(y)
    return total_loss / n, correct / n


# ---------------- Optuna ----------------
def objective(trial, train_set, val_set, network_input):
    lr = trial.suggest_float("lr", 1e-4, 1e-2, log=True)
    hidden_units = trial.suggest_categorical("hidden_units", [16, 32, 64])
    dropout = trial.suggest_float("dropout", 0.1, 0.5)
    batch_size = trial.suggest_categorical("batch_size", [64, 128, 256])
    weight_decay = trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True)

    torch.manual_seed(SEED)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                              num_workers=NUM_WORKERS, pin_memory=True,
                              persistent_workers=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False,
                            num_workers=NUM_WORKERS, pin_memory=True,
                            persistent_workers=True)
    model = optimizer = None

    try:
        model = GraveXModelV4(input_shape=network_input, hidden_units=hidden_units,
                              output_shape=1, dropout=dropout).to(device)
        loss_fn = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

        for epoch in range(TUNE_EPOCHS):
            train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer)
            val_loss, val_acc = evaluate(model, val_loader, loss_fn)
            print(f"Trial {trial.number} | epoch {epoch} | train loss {train_loss:.4f} | "
                  f"val loss {val_loss:.4f} | val acc {val_acc:.4f}")

            trial.report(val_acc, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

        trial.set_user_attr("val_loss", val_loss)
        return val_acc  # Accuracy fra sidste epoch

    except torch.cuda.OutOfMemoryError:
        print(f"Trial {trial.number}: ikke nok GPU-hukommelse, forsoeget afbrydes")
        raise optuna.TrialPruned()

    finally:
        del model, optimizer, train_loader, val_loader
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main():
    print(device)

    full_train = RealVsAIDataset(TRAIN_CSV, root, transform=transform)
    network_input = image_dimensions(full_train, True)
    train_set, val_set = make_splits(full_train)
    print(f"Train: {len(train_set)} billeder | Val: {len(val_set)} billeder")

    study = optuna.create_study(
        direction="maximize",
        study_name="graveX_v4",
        storage="sqlite:///tuning.db",  # Gemmer undervejs, kan genoptages
        load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=SEED),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1),
    )
    study.optimize(lambda t: objective(t, train_set, val_set, network_input),
                   n_trials=N_TRIALS)

    print("\nBedste forsoeg:")
    print(f"  Val accuracy: {study.best_value:.4f}")
    for key, value in study.best_params.items():
        print(f"  {key}: {value}")

    study.trials_dataframe().to_csv("tuning_resultater.csv", index=False)
    print("Alle forsoeg gemt i tuning_resultater.csv")


if __name__ == "__main__":
    main()