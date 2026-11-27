from Modellen.Models import GraveXModelV3
from Modellen.DataImport import RealVsAIDataset, image_dimensions
from torchvision import transforms
from PIL import Image
import torch
import random


from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image


device = "cuda" if torch.cuda.is_available() else "cpu"
root = "data/my_real_vs_ai_dataset/my_real_vs_ai_dataset"
epochs = 1
BATCH_SIZE = 128

transform = transforms.Compose([
    transforms.ToTensor()
])


train_set = RealVsAIDataset("data/new_val_labels.csv", root, transform=transform)
network_input=image_dimensions(train_set, True)

model = GraveXModelV3(input_shape=network_input, hidden_units=16, output_shape=1)
model.load_state_dict(torch.load("Modellen/GraveXModelV3_weights.pth", map_location="cpu"))
model.eval()

idx = random.randint(0, len(train_set) - 1)
image, label = train_set[idx]
image = image.unsqueeze(0)
print(model)


outputs = model(image)
predicted_class = outputs.argmax(dim=1).item()
targets = [ClassifierOutputTarget(predicted_class)]

cam = GradCAM(model=model, target_layers=[model.layer_stack[3][5]])
heatmap = cam(input_tensor=image, targets=targets)[0]

rgb_float = image.squeeze(0).permute(1, 2, 0).cpu().numpy()
overlay = show_cam_on_image(rgb_float, heatmap, use_rgb=True)

Image.fromarray(overlay).save("gradcam.png")