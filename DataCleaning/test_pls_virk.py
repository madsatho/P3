import numpy as np
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from torchvision.models import MobileNet_V2_Weights
from torch.utils.data import DataLoader
from Modellen.DataImport import RealVsAIDataset
import time

THRESHOLD = 0.975
device = "cuda" if torch.cuda.is_available() else "cpu"
weights = MobileNet_V2_Weights.DEFAULT

if __name__ == "__main__":
    # ---------- Step 1: one embedding per image ----------
    dataset = RealVsAIDataset("../data/real_labels.csv", "../data/my_real_vs_ai_dataset/my_real_vs_ai_dataset", transform=weights.transforms())
    loader = DataLoader(dataset, batch_size=128, shuffle=False, num_workers=4)

    model = models.mobilenet_v2(weights=weights)
    model.classifier = nn.Identity()
    model.eval().to(device)


    if os.path.exists("embeddings.pt"):
        E = torch.load("embeddings.pt", map_location=device)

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
        torch.save(E, "embeddings.pt")

    N = len(E)

    # ---------- Step 2: find near-duplicates, one image at a time ----------
    removed = torch.zeros(N, dtype=torch.bool, device=device)

    for i in range(N - 1):
        if removed[i]:
            continue                                      # already a duplicate, skip it
        sims = E[i + 1:] @ E[i]                           # cosine to all LATER images (N-i-1 numbers)
        removed[i + 1:] |= sims > THRESHOLD             # mark the later ones that are too similar

        if i % 200 == 0:
            print(i, "of", len(E), "images")

    # ---------- Step 3: save the result. Nothing is deleted! ----------
    removed_idx = removed.nonzero().flatten().cpu().numpy()
    names = dataset.annotations.iloc[removed_idx, 1]      # the filename column
    names.to_csv("duplicates_to_review.csv", index=False)
    print(f"{len(removed_idx)} of {N} images flagged as duplicates")

    # ---------- Step 4: show 3 random flagged pairs ---------- #Dette står jeg ikke ved btw
    import random
    import matplotlib.pyplot as plt

    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)  # ImageNet stats used by weights.transforms()
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


    def get_image(idx):
        x, label = dataset[idx]  # same loading path as the embedding step
        img = (x * std + mean).clamp(0, 1)  # undo normalization
        return img.permute(1, 2, 0).numpy(), label


    all_names = dataset.annotations.iloc[:, 1]

    if len(removed_idx) > 0:
        sample = random.sample(list(removed_idx), min(5, len(removed_idx)))
        fig, axes = plt.subplots(len(sample), 2, figsize=(8, 4 * len(sample)), squeeze=False)

        for row, dup in enumerate(sample):
            # find the most similar earlier image that was kept
            sims = E[:dup].float() @ E[dup].float()
            sims[removed[:dup]] = -1  # ignore other duplicates
            orig = sims.argmax().item()

            for col, (idx, title) in enumerate([(orig, "Kept"), (dup, "Flagged duplicate")]):
                img, label = get_image(idx)
                axes[row, col].imshow(img)
                axes[row, col].set_title(f"{title} (label {label})\n{all_names.iloc[idx]}", fontsize=8)
                axes[row, col].axis("off")

            print(f"Pair {row + 1}: cosine similarity {sims[orig].item():.4f}")

        plt.tight_layout()
        plt.show()