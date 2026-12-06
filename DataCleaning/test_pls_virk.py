import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from torchvision.models import MobileNet_V2_Weights
from torch.utils.data import DataLoader
from Modellen.DataImport import RealVsAIDataset
import time

THRESHOLD = 0.875
device = "cuda" if torch.cuda.is_available() else "cpu"
weights = MobileNet_V2_Weights.DEFAULT
label = 0
real_or_fake = 'real' if label == 1 else 'fake'

if __name__ == "__main__":
    # ---------- Step 1: one embedding per image ----------
    dataset = RealVsAIDataset(f"../data/{real_or_fake}_labels.csv", "../data/my_real_vs_ai_dataset/my_real_vs_ai_dataset", transform=weights.transforms())
    loader = DataLoader(dataset, batch_size=128, shuffle=False, num_workers=4)

    model = models.mobilenet_v2(weights=weights)
    model.classifier = nn.Identity()
    model.eval().to(device)


    if os.path.exists(f"embeddings_{real_or_fake}.pt"):
        E = torch.load(f"embeddings_{real_or_fake}.pt", map_location=device)

    else:
        parts = []
        with torch.no_grad():
            start = time.time()
            for x, _ in loader:
                f = F.normalize(model(x.to(device)), dim=1)   # length 1 -> dot product = cosine
                parts.append(f.half().cpu())                  # fp16 on CPU to save memory

                if len(parts) % 50 == 0:
                    print(len(parts) * 128, "of", len(dataset), "images,", round(time.time() - start), "seconds")

        E = torch.cat(parts).to(device)  # N x 1280, about 0.5 GB for 200k
        torch.save(E, f"embeddings_{real_or_fake}.pt")

    N = len(E)

    # ---------- Step 2: find near-duplicates, one image at a time ----------
    removed = torch.zeros(N, dtype=torch.bool, device=device)

    for i in range(N - 1):
        if removed[i]:
            continue                                      # already a duplicate, skip it
        sims = E[i + 1:] @ E[i]                           # cosine to all LATER images (N-i-1 numbers)
        removed[i + 1:] |= sims > THRESHOLD             # mark the later ones that are too similar

        if i % 500 == 0:
            print(i, "of", len(E), "images")

    # ---------- Step 3: save the result. Nothing is deleted! ----------
    removed_idx = removed.nonzero().flatten().cpu().numpy()
    col = dataset.annotations.columns.get_loc("filename")
    names = dataset.annotations.iloc[removed_idx, col]     # the filename column
    names.to_csv(f"duplicates_to_review_{real_or_fake}.csv", index=False)
    print(f"{len(removed_idx)} of {N} images flagged as duplicates")

