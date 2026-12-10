import os.path
import inspect

import torch
from torch import nn #<--- Fordi jeg ik vil skrive torch.nn.Module hver gang
import torchmetrics
from torch.utils.data import DataLoader
from torchvision import transforms
from Modellen.DataImport import RealVsAIDataset, image_dimensions
from Modellen.Models import GraveXModelV4_BN
from TrainTest import train_n_test


# Setup device-agnostic code
device = "cuda" if torch.cuda.is_available() else "cpu"
root = os.path.join("..","data/my_real_vs_ai_dataset/my_real_vs_ai_dataset")
epochs = 7
BATCH_SIZE = 128  # Tunet (trial 9)

# Tunede hyperparametre (bedste forsoeg i tuningen, trial 9)
HIDDEN_UNITS = 32
DROPOUT = 0.42
LEARNING_RATE = 5.17e-4
WEIGHT_DECAY = 3.95e-6

transform = transforms.Compose([
    #transforms.Resize((256, 256)), <--- Ikke nødvendig
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5103, 0.4205, 0.3812], std=[0.2764, 0.2515, 0.2533])
])

def main():
    print(device)

    # Check available GPU memory and total GPU memory
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
        total_free_gpu_memory, total_gpu_memory = torch.cuda.mem_get_info()
        print(f"Total free GPU memory: {round(total_free_gpu_memory * 1e-9, 3)} GB")
        print(f"Total GPU memory: {round(total_gpu_memory * 1e-9, 3)} GB \n")



    train_set = RealVsAIDataset("../data/final_train_labels.csv", root, transform=transform)
    test_set = RealVsAIDataset("../data/final_test_labels.csv", root, transform=transform)

    #data_loaded_test(train_set, test_set)
    network_input=image_dimensions(train_set, True)

    #Vi bruger nu dataloader der deler de storer "lister" op i små bidder (batches) så de er nemere at arbejde med!
    # Turn datasets into iterables (batches)
    train_dataloader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True, persistent_workers=True)
    test_dataloader = DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True, persistent_workers=True)

    # Let's check out what we've created
    print(f"Length of train dataloader: {len(train_dataloader)} batches of {BATCH_SIZE}")
    print(f"Length of test dataloader: {len(test_dataloader)} batches of {BATCH_SIZE}") #<--- 12.5% af data btw :(


    # Dropout sendes kun med, hvis modellen tager det som argument
    model_kwargs = dict(input_shape=network_input, hidden_units=HIDDEN_UNITS, output_shape=1)
    if "dropout" in inspect.signature(GraveXModelV4_BN.__init__).parameters:
        model_kwargs["dropout"] = DROPOUT
    else:
        print("OBS: GraveXModelV4_BN tager ikke et dropout-argument, dropout er IKKE sat")
    model = GraveXModelV4_BN(**model_kwargs)
    model.to(device) # Sætter modellen på min GPU


    # Setup loss function and optimizer
    loss_fn = nn.BCEWithLogitsLoss() # BCE står for binary cross entropy (Claude was here...{to fix bug})
    acc_fn = torchmetrics.Accuracy(task='binary').to(device) #<-- Denne er ik med i tutorial men burde virke :)
    optimizer = torch.optim.Adam(params=model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY) #Adam er mere tilgivende end SGD, men StatQuest har et tutorial på at finde learning rate hvis nødvendigt.


    train_n_test(train_dataloader, test_dataloader, model, loss_fn, acc_fn, optimizer, device, epochs, save=True)


if __name__ == "__main__":
    main()
