
import os
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from torchvision.datasets import CIFAR10
from torchvision.models import resnet18
from PIL import Image

print("AI-SHIELD - Adversarial Detector Training")

# Configuration
SEED = 42
BATCH_SIZE = 32
EPOCHS = 5
LEARNING_RATE = 0.001
MAX_CLEAN = 550
MAX_FGSM = 275
MAX_PGD = 275

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", DEVICE)

# Image transformation
transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor()
])

# Load clean CIFAR-10 images
clean_dataset = CIFAR10(
    root="dataset/cifar10",
    train=False,
    download=False,
    transform=transform
)

clean_images = []
for image, _ in clean_dataset:
    clean_images.append(image)
    if len(clean_images) >= MAX_CLEAN:
        break

# Load adversarial image paths
fgsm_dir = "dataset/adversarial/fgsm"
pgd_dir = "dataset/adversarial/pgd"

fgsm_files = sorted([
    os.path.join(fgsm_dir, f)
    for f in os.listdir(fgsm_dir)
    if f.lower().endswith(".png")
])[:MAX_FGSM]

pgd_files = sorted([
    os.path.join(pgd_dir, f)
    for f in os.listdir(pgd_dir)
    if f.lower().endswith(".png")
])[:MAX_PGD]

print("Clean images:", len(clean_images))
print("FGSM images:", len(fgsm_files))
print("PGD images:", len(pgd_files))

class AdversarialDataset(Dataset):
    def __init__(self, clean, fgsm, pgd):
        self.samples = []

        # Label 0 = clean
        for image in clean:
            self.samples.append((image, 0))

        # Label 1 = adversarial
        for path in fgsm + pgd:
            self.samples.append((path, 1))

        random.shuffle(self.samples)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image, label = self.samples[index]

        if isinstance(image, str):
            image = Image.open(image).convert("RGB")
            image = transform(image)

        return image, torch.tensor(label, dtype=torch.long)

dataset = AdversarialDataset(clean_images, fgsm_files, pgd_files)

# Split training and validation data
train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size

train_dataset, val_dataset = random_split(
    dataset,
    [train_size, val_size],
    generator=torch.Generator().manual_seed(SEED)
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print("Training samples:", len(train_dataset))
print("Validation samples:", len(val_dataset))

# Build binary ResNet18 detector
model = resnet18(weights=None)
model.conv1 = nn.Conv2d(
    3, 64, kernel_size=3, stride=1, padding=1, bias=False
)
model.maxpool = nn.Identity()
model.fc = nn.Linear(model.fc.in_features, 2)
model.to(DEVICE)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

# Training
for epoch in range(EPOCHS):
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for images, labels in train_loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        predictions = outputs.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    train_accuracy = 100 * correct / total

    # Validation
    model.eval()
    val_correct = 0
    val_total = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            val_correct += (predictions == labels).sum().item()
            val_total += labels.size(0)

    val_accuracy = 100 * val_correct / val_total

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"Loss: {total_loss / len(train_loader):.4f} "
        f"Training Accuracy: {train_accuracy:.2f}% "
        f"Validation Accuracy: {val_accuracy:.2f}%"
    )

# Save trained detector
os.makedirs("models", exist_ok=True)

torch.save({
    "model_state_dict": model.state_dict(),
    "classes": ["Clean", "Adversarial"],
    "validation_accuracy": val_accuracy
}, "models/adversarial_detector.pth")

print("\nDetector saved successfully!")
print("Location: models/adversarial_detector.pth")
print("ADVERSARIAL DETECTOR TRAINING COMPLETED!")
