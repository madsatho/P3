import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from torchvision.models import MobileNet_V2_Weights
import os
import pandas as pd
from PIL import Image


weights = MobileNet_V2_Weights.DEFAULT


def get_image_and_label(filename, csv_file, root_dir, transform=None):
    annotations = pd.read_csv(csv_file)

    # Find the row for this filename (column 1 = filename)
    row = annotations[annotations.iloc[:, 1] == filename]

    label = int(row.iloc[0, 2])  # column 2 = label

    # 1 = real, 0 = AI
    subfolder = "real" if label == 1 else "ai_images"
    img_path = os.path.join(root_dir, subfolder, filename)

    image = Image.open(img_path).convert("RGB")  # always 3 channels

    if transform:
        image = transform(image)

    return image, label


csv_file_0 = "../data/train_labels.csv"
csv_file_1 = "../data/val_labels.csv"
root_dir = "../data/my_real_vs_ai_dataset/my_real_vs_ai_dataset"

# Get two images as PIL (no transform yet, so they're easy to plot)
img1, label1 = get_image_and_label(
    "0B96Q8K85K.jpg", csv_file=csv_file_0, root_dir=root_dir
)
img2, label2 = get_image_and_label(
    "0BLEO0FWIY.jpg", csv_file=csv_file_1, root_dir=root_dir
)

# Model + the preprocessing that matches the weights
weights = models.MobileNet_V2_Weights.DEFAULT

preprocess = weights.transforms()

model = models.mobilenet_v2(weights=weights)
model.classifier = nn.Identity()  # removes the classification layer -> embedding
model.eval()

# Preprocess -> tensors, then stack into a batch of 2
i = preprocess(img1)
j = preprocess(img2)
x = torch.stack([i, j])

with torch.no_grad():
    e1, e2 = model(x)

print("Labels:", label1, label2)
print("Embedding shape:", e1.shape)  # 1280 values
print("Cosine similarity:", F.cosine_similarity(e1, e2, dim=0).item())

# Plot the original (un-normalized) images
plt.subplot(1, 2, 1)
plt.imshow(img1)
plt.title(f"label: {label1}")
plt.subplot(1, 2, 2)
plt.imshow(img2)
plt.title(f"label: {label2}")
plt.show()