import torch
from timeit import default_timer as timer


def _evaluate(model, loader, loss_fn, device):
    """Loss og accuracy over hele saettet, vaegtet efter antal billeder."""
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


def train_with_early_stopping(model, train_loader, val_loader, loss_fn, optimizer, device,
                              max_epochs=40, patience=5, min_delta=0.0,
                              monitor="val_loss", test_loader=None, save_path=None):
    """
    Traener indtil valideringsresultatet ikke er blevet bedre i `patience` epochs i traek.

    monitor:     "val_loss" (lavere er bedre) eller "val_acc" (hoejere er bedre)
    min_delta:   mindste forbedring, der tael som en forbedring
    test_loader: bruges KUN til sidst, paa den bedste model. Send None, mens du
                 sammenligner modeller, saa testsaettet ikke bruges til at vaelge.
    save_path:   hvis sat, gemmes vaegtene fra den BEDSTE epoch her
    """
    assert monitor in ("val_loss", "val_acc")
    sign = -1 if monitor == "val_loss" else 1   # sign * vaerdi skal vokse

    start = timer()
    history = {"train_loss": [], "val_loss": [], "val_acc": []}
    best_score, best_epoch, best_state = None, -1, None
    epochs_without_improvement = 0

    for epoch in range(max_epochs):
        # --- Traening ---
        model.train()
        train_loss = 0.0
        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            y_pred = model(X).squeeze(1)
            loss = loss_fn(y_pred, y.float())
            train_loss += loss.item()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        train_loss /= len(train_loader)

        # --- Validering ---
        val_loss, val_acc = _evaluate(model, val_loader, loss_fn, device)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        score = sign * (val_loss if monitor == "val_loss" else val_acc)
        improved = best_score is None or score > best_score + min_delta
        if improved:
            best_score, best_epoch = score, epoch
            # Kopi paa CPU, saa den ikke fylder GPU-hukommelse
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        print(f"Epoch {epoch} | train loss {train_loss:.4f} | val loss {val_loss:.4f} | "
              f"val acc {val_acc:.4f} | {'NY BEDSTE' if improved else f'ingen forbedring ({epochs_without_improvement}/{patience})'} | "
              f"{timer() - start:.0f} s")

        if epochs_without_improvement >= patience:
            print(f"Early stopping efter epoch {epoch}. Bedste epoch: {best_epoch}")
            break

    # Gendan den bedste model
    model.load_state_dict(best_state)
    result = {"history": history, "best_epoch": best_epoch,
              "best_val_loss": history["val_loss"][best_epoch],
              "best_val_acc": history["val_acc"][best_epoch],
              "epochs_run": len(history["val_loss"])}

    if save_path is not None:
        torch.save(model.state_dict(), save_path)
        print(f"Bedste model (epoch {best_epoch}) gemt i {save_path}")

    if test_loader is not None:
        test_loss, test_acc = _evaluate(model, test_loader, loss_fn, device)
        result["test_loss"], result["test_acc"] = test_loss, test_acc
        print(f"Test (bedste model): loss {test_loss:.4f} | acc {test_acc:.4f}")

    return result
