
import os
import torch
import torch.nn as nn
import torch.optim as optim

from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader


# ==========================================
# 1. CONFIGURATION
# ==========================================

BATCH_SIZE = 32
EPOCHS = 2
LEARNING_RATE = 0.001

DATA_DIR = "dataset/cifar10"
MODEL_DIR = "models"

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("====================================")
print("       AI-SHIELD CLASSIFIER")
print("====================================")
print("Training device:", device)


# ==========================================
# 2. IMAGE PREPROCESSING
# ==========================================

transform_train = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomCrop(32, padding=4),
    transforms.ToTensor(),
    transforms.Normalize(
        (0.4914, 0.4822, 0.4465),
        (0.2470, 0.2435, 0.2616)
    )
])

transform_test = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        (0.4914, 0.4822, 0.4465),
        (0.2470, 0.2435, 0.2616)
    )
])


# ==========================================
# 3. LOAD CIFAR-10 DATASET
# ==========================================

print("\nLoading CIFAR-10 dataset...", flush=True)

train_dataset = datasets.CIFAR10(
    root=DATA_DIR,
    train=True,
    download=True,
    transform=transform_train
)

test_dataset = datasets.CIFAR10(
    root=DATA_DIR,
    train=False,
    download=True,
    transform=transform_test
)

print("Training images:", len(train_dataset))
print("Testing images:", len(test_dataset))

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# ==========================================
# 4. CREATE RESNET18 MODEL
# ==========================================

print("\nInitializing ResNet18 model...", flush=True)

model = models.resnet18(weights=None)

# Modify ResNet18 for CIFAR-10 images (32x32)
model.conv1 = nn.Conv2d(
    3,
    64,
    kernel_size=3,
    stride=1,
    padding=1,
    bias=False
)

model.maxpool = nn.Identity()

# CIFAR-10 has 10 classes
model.fc = nn.Linear(
    model.fc.in_features,
    10
)

model = model.to(device)


# ==========================================
# 5. LOSS FUNCTION AND OPTIMIZER
# ==========================================

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# ==========================================
# 6. TRAINING
# ==========================================

print("\nStarting model training...\n", flush=True)

for epoch in range(EPOCHS):

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for batch_index, (images, labels) in enumerate(train_loader):

        images = images.to(device)
        labels = labels.to(device)

        # Clear previous gradients
        optimizer.zero_grad()

        # Forward propagation
        outputs = model(images)

        # Calculate loss
        loss = criterion(outputs, labels)

        # Backpropagation
        loss.backward()

        # Update model parameters
        optimizer.step()

        running_loss += loss.item()

        _, predicted = outputs.max(1)

        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

        # Display training progress
        if batch_index % 100 == 0:
            print(
                f"Epoch {epoch + 1}/{EPOCHS} "
                f"| Batch {batch_index}/{len(train_loader)} "
                f"| Loss: {loss.item():.4f}",
                flush=True
            )

    accuracy = 100 * correct / total

    print(
        f"\nEpoch [{epoch + 1}/{EPOCHS}] "
        f"Average Loss: {running_loss / len(train_loader):.4f} "
        f"Training Accuracy: {accuracy:.2f}%\n",
        flush=True
    )


# ==========================================
# 7. MODEL EVALUATION
# ==========================================

print("Evaluating model on test dataset...", flush=True)

model.eval()

correct = 0
total = 0

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)

        _, predicted = outputs.max(1)

        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

test_accuracy = 100 * correct / total

print("\n====================================")
print(f"Test Accuracy: {test_accuracy:.2f}%")
print("====================================")


# ==========================================
# 8. SAVE TRAINED MODEL
# ==========================================

model_path = os.path.join(
    MODEL_DIR,
    "cifar10_resnet18.pth"
)

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "classes": train_dataset.classes,
        "test_accuracy": test_accuracy
    },
    model_path
)

print("\nModel saved successfully!")
print("Model location:", model_path)


# ==========================================
# 9. TRAINING COMPLETED
# ==========================================

print("\n====================================")
print("   CIFAR-10 TRAINING COMPLETED")
print("====================================")
