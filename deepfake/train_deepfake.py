
import os
import random
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from torchvision.models import ResNet18_Weights
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True

# Configuration
DATA_DIR = Path("dataset")
MODEL_PATH = "models/deepfake_detector.pth"
IMAGE_SIZE = 160
BATCH_SIZE = 16
EPOCHS = 8
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Using device:", DEVICE)


class FaceDataset(Dataset):
    def __init__(self, samples, transform):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        image = Image.open(path).convert("RGB")
        image = self.transform(image)
        return image, label


train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(8),
    transforms.ColorJitter(
        brightness=0.15, contrast=0.15, saturation=0.1
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

val_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])


def get_images(folder, label):
    extensions = {".jpg", ".jpeg", ".png", ".webp"}
    files = [
        p for p in (DATA_DIR / folder).rglob("*")
        if p.is_file() and p.suffix.lower() in extensions
    ]
    files.sort()
    return [(str(p), label) for p in files]


def main():
    random.seed(42)
    torch.manual_seed(42)

    real = get_images("real_faces", 0)
    fake = get_images("fake_faces", 1)

    print("Real images:", len(real))
    print("Fake images:", len(fake))

    count = min(len(real), len(fake))

    if count < 100:
        raise RuntimeError("Not enough images in dataset folders.")

    # Use equal numbers from both classes
    random.shuffle(real)
    random.shuffle(fake)

    real = real[:count]
    fake = fake[:count]

    split = int(count * 0.8)

    train_samples = real[:split] + fake[:split]
    val_samples = real[split:] + fake[split:]

    random.shuffle(train_samples)
    random.shuffle(val_samples)

    train_loader = DataLoader(
        FaceDataset(train_samples, train_transform),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        FaceDataset(val_samples, val_transform),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    # Load pretrained ResNet18
    print("\nLoading pretrained ResNet18...")
    weights = ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)

    # Freeze early layers
    for param in model.parameters():
        param.requires_grad = False

    # Fine-tune deeper layers
    for param in model.layer3.parameters():
        param.requires_grad = True

    for param in model.layer4.parameters():
        param.requires_grad = True

    model.fc = nn.Linear(model.fc.in_features, 2)

    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=0.0001,
        weight_decay=0.0001
    )

    best_accuracy = 0.0

    os.makedirs("models", exist_ok=True)

    for epoch in range(EPOCHS):
        model.train()

        total_loss = 0
        train_correct = 0
        train_total = 0

        for images, labels in train_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            train_correct += (
                outputs.argmax(1) == labels
            ).sum().item()

            train_total += labels.size(0)

        train_accuracy = 100 * train_correct / train_total

        # Validation
        model.eval()

        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(DEVICE)
                labels = labels.to(DEVICE)

                outputs = model(images)
                predictions = outputs.argmax(1)

                val_correct += (
                    predictions == labels
                ).sum().item()

                val_total += labels.size(0)

        val_accuracy = 100 * val_correct / val_total

        print(
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"Loss: {total_loss / len(train_loader):.4f} | "
            f"Train accuracy: {train_accuracy:.2f}% | "
            f"Validation accuracy: {val_accuracy:.2f}%"
        )

        # Save best validation model
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy

            torch.save({
                "architecture": "resnet18",
                "model_state_dict": model.state_dict(),
                "classes": ["Real", "Fake"],
                "image_size": IMAGE_SIZE,
                "validation_accuracy": best_accuracy
            }, MODEL_PATH)

            print("Best model saved!")

    print("\nTraining completed.")
    print(f"Best validation accuracy: {best_accuracy:.2f}%")
    print("Model saved to:", MODEL_PATH)


if __name__ == "__main__":
    main()
