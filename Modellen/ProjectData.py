import os.path
import inspect

import torch
from torch import nn #<--- Fordi jeg ik vil skrive torch.nn.Module hver gang
from torch.utils.data import DataLoader
from torchvision import transforms
from Modellen.DataImport import RealVsAIDataset, image_dimensions
from Modellen.Models import GraveXModelV4_BN
from TrainEarlyStop import train_with_early_stopping


# Setup device-agnostic code
device = "cuda" if torch.cuda.is_available() else "cpu"
root = os.path.join("..","data/my_real_vs_ai_dataset/my_real_vs_ai_dataset")
BATCH_SIZE = 128  # Tunet (trial 9)

# Early stopping: træner op til MAX_EPOCHS, men stopper hvis valideringstabet
# ikke er blevet bedre i PATIENCE epochs i træk. Den bedste epoch gendannes.
MAX_EPOCHS = 15
PATIENCE = 5

# Tunede hyperparametre (bedste forsøg i tuningen, trial 9)
HIDDEN_UNITS = 32
DROPOUT = 0.42
LEARNING_RATE = 5.17e-4
WEIGHT_DECAY = 3.95e-6

transform = transforms.Compose([
    #transforms.Resize((256, 256)), <--- Ikke nødvendig
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5103, 0.4205, 0.3812], std=[0.2764, 0.2515, 0.2533])
])


def adapt_classifier(model, sample):
    """
    Det sidste lineaere lag i Models.py har hardcodede stoerrelser (28x28-billeder).
    Her beregnes den rigtige stoerrelse ud fra et rigtigt billede, og laget erstattes.
    """
    if not hasattr(model, "classifier"):
        return
    body = model.conv_block if hasattr(model, "conv_block") else model.layer_stack
    model.eval()
    with torch.no_grad():
        n_feat = body(sample.unsqueeze(0)).numel()
    old = model.classifier[-1]
    if old.in_features != n_feat:
        print(f"Tilpasser lineaert lag: {old.in_features} -> {n_feat} indgange")
        model.classifier[-1] = nn.Linear(n_feat, old.out_features)


def main():
    print(device)

    # Check available GPU memory and total GPU memory
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
        total_free_gpu_memory, total_gpu_memory = torch.cuda.mem_get_info()
        print(f"Total free GPU memory: {round(total_free_gpu_memory * 1e-9, 3)} GB")
        print(f"Total GPU memory: {round(total_gpu_memory * 1e-9, 3)} GB \n")


    train_set = RealVsAIDataset("../data/final_train_labels.csv", root, transform=transform)
    val_set = RealVsAIDataset("../data/final_val_labels.csv", root, transform=transform)
    test_set = RealVsAIDataset("../data/final_test_labels.csv", root, transform=transform)

    #data_loaded_test(train_set, test_set)
    network_input=image_dimensions(train_set, True)

    #Vi bruger nu dataloader der deler de storer "lister" op i små bidder (batches) så de er nemere at arbejde med!
    # Turn datasets into iterables (batches)
    train_dataloader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True, persistent_workers=True)
    val_dataloader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True, persistent_workers=True)
    test_dataloader = DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True, persistent_workers=True)

    # Let's check out what we've created
    print(f"Length of train dataloader: {len(train_dataloader)} batches of {BATCH_SIZE}")
    print(f"Length of val dataloader: {len(val_dataloader)} batches of {BATCH_SIZE}")
    print(f"Length of test dataloader: {len(test_dataloader)} batches of {BATCH_SIZE}")


    # Dropout sendes kun med, hvis modellen tager det som argument
    model_kwargs = dict(input_shape=network_input, hidden_units=HIDDEN_UNITS, output_shape=1)
    if "dropout" in inspect.signature(GraveXModelV4_BN.__init__).parameters:
        model_kwargs["dropout"] = DROPOUT
    else:
        print("OBS: GraveXModelV4_BN tager ikke et dropout-argument, dropout er IKKE sat")
    model = GraveXModelV4_BN(**model_kwargs)
    adapt_classifier(model, train_set[0][0])
    model.to(device) # Sætter modellen på min GPU


    # Setup loss function and optimizer
    loss_fn = nn.BCEWithLogitsLoss() # BCE står for binary cross entropy (Claude was here...{to fix bug})
    optimizer = torch.optim.Adam(params=model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY) #Adam er mere tilgivende end SGD, men StatQuest har et tutorial på at finde learning rate hvis nødvendigt.


    # Early stopping paa valideringssaettet. Testsaettet bruges kun een gang til sidst,
    # paa den bedste model.
    result = train_with_early_stopping(
        model, train_dataloader, val_dataloader, loss_fn, optimizer, device,
        max_epochs=MAX_EPOCHS, patience=PATIENCE, monitor="val_loss",
        test_loader=test_dataloader,
        save_path=f"{type(model).__name__}_best.pth",
    )
    print(f"Bedste epoch: {result['best_epoch']} | val acc: {result['best_val_acc']:.4f} | "
          f"test acc: {result['test_acc']:.4f}")


if __name__ == "__main__":
    main()
