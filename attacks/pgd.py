
import os
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torchvision.utils import save_image
from torchvision.models import resnet18

print("PGD Attack - AI-SHIELD")

# Configuration
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EPSILON = 0.03
ALPHA = 0.007
STEPS = 10
BATCH_SIZE = 32
MAX_IMAGES = 500

print("Device:", DEVICE)

# CIFAR-10 normalization
MEAN = torch.tensor([0.4914, 0.4822, 0.4465], device=DEVICE).view(1, 3, 1, 1)
STD = torch.tensor([0.2470, 0.2435, 0.2616], device=DEVICE).view(1, 3, 1, 1)

def normalize(images):
    return (images - MEAN) / STD

# Load trained classifier
model = resnet18(weights=None)
model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
model.maxpool = nn.Identity()
model.fc = nn.Linear(model.fc.in_features, 10)

checkpoint = torch.load(
    "models/cifar10_resnet18.pth",
    map_location=DEVICE,
    weights_only=False
)
model.load_state_dict(checkpoint["model_state_dict"])
model.to(DEVICE)
model.eval()

print("Model loaded successfully!")

# Load test data in pixel range [0, 1]
transform = transforms.ToTensor()

test_dataset = torchvision.datasets.CIFAR10(
    root="dataset/cifar10",
    train=False,
    download=False,
    transform=transform
)

test_loader = torch.utils.data.DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

criterion = nn.CrossEntropyLoss()

output_dir = "dataset/adversarial/pgd"
os.makedirs(output_dir, exist_ok=True)

total = 0
clean_correct = 0
adversarial_correct = 0
fooled = 0
saved = 0

print("\nGenerating PGD adversarial images...")

for images, labels in test_loader:
    if total >= MAX_IMAGES:
        break

    remaining = MAX_IMAGES - total
    images = images[:remaining].to(DEVICE)
    labels = labels[:remaining].to(DEVICE)

    # Evaluate clean images
    with torch.no_grad():
        clean_outputs = model(normalize(images))
        clean_predictions = clean_outputs.argmax(dim=1)

    clean_mask = clean_predictions.eq(labels)
    clean_correct += clean_mask.sum().item()

    # Start PGD from original images
    adversarial = images.clone()

    for step in range(STEPS):
        adversarial = adversarial.detach().requires_grad_(True)

        outputs = model(normalize(adversarial))
        loss = criterion(outputs, labels)

        model.zero_grad()
        loss.backward()

        # Gradient ascent on classification loss
        with torch.no_grad():
            adversarial = adversarial + ALPHA * adversarial.grad.sign()

            # Project perturbation into epsilon ball
            delta = torch.clamp(
                adversarial - images,
                min=-EPSILON,
                max=EPSILON
            )

            adversarial = torch.clamp(images + delta, 0, 1)

    # Evaluate adversarial images
    with torch.no_grad():
        adversarial_outputs = model(normalize(adversarial))
        adversarial_predictions = adversarial_outputs.argmax(dim=1)

    adversarial_mask = adversarial_predictions.eq(labels)
    adversarial_correct += adversarial_mask.sum().item()

    fooled += (clean_mask & ~adversarial_mask).sum().item()

    # Save adversarial examples
    for i in range(images.size(0)):
        if saved < MAX_IMAGES:
            save_image(
                adversarial[i].detach().cpu(),
                os.path.join(output_dir, f"pgd_{saved + 1}.png")
            )
            saved += 1

    total += images.size(0)
    print(f"Processed {total}/{MAX_IMAGES} images")

# Calculate results
clean_accuracy = 100 * clean_correct / total
adversarial_accuracy = 100 * adversarial_correct / total

attack_success_rate = (
    100 * fooled / clean_correct if clean_correct else 0
)

print("\n====================================")
print("       PGD ATTACK RESULTS")
print("====================================")
print(f"Images processed: {total}")
print(f"Accuracy before attack: {clean_accuracy:.2f}%")
print(f"Accuracy after attack: {adversarial_accuracy:.2f}%")
print(f"Attack success rate: {attack_success_rate:.2f}%")
print(f"Epsilon: {EPSILON}")
print(f"Alpha: {ALPHA}")
print(f"Steps: {STEPS}")
print(f"Saved images: {output_dir}")
print("\nPGD ATTACK COMPLETED!")
