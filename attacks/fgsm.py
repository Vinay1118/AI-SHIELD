
import os
import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from torchvision.utils import save_image


# ==========================================
# 1. CONFIGURATION
# ==========================================

MODEL_PATH = "models/cifar10_resnet18.pth"
DATA_DIR = "dataset/cifar10"
OUTPUT_DIR = "dataset/adversarial/fgsm"

BATCH_SIZE = 32
EPSILON = 0.03
NUM_IMAGES = 500

os.makedirs(OUTPUT_DIR, exist_ok=True)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("FGSM Attack - AI-SHIELD")
print("Device:", device)


# ==========================================
# 2. LOAD DATASET
# ==========================================

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        (0.4914, 0.4822, 0.4465),
        (0.2470, 0.2435, 0.2616)
    )
])

test_dataset = datasets.CIFAR10(
    root=DATA_DIR,
    train=False,
    download=False,
    transform=transform
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# ==========================================
# 3. LOAD TRAINED MODEL
# ==========================================

model = models.resnet18(weights=None)

model.conv1 = nn.Conv2d(
    3, 64, kernel_size=3, stride=1,
    padding=1, bias=False
)

model.maxpool = nn.Identity()
model.fc = nn.Linear(model.fc.in_features, 10)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device
)

model.load_state_dict(checkpoint["model_state_dict"])
model.to(device)
model.eval()

classes = checkpoint["classes"]

print("Model loaded successfully!")
print("Original test accuracy:", checkpoint["test_accuracy"])


# ==========================================
# 4. FGSM ATTACK FUNCTION
# ==========================================

def fgsm_attack(image, epsilon, gradient):

    perturbed_image = (
        image + epsilon * gradient.sign()
    )

    perturbed_image = torch.clamp(
        perturbed_image, 0, 1
    )

    return perturbed_image


# ==========================================
# 5. GENERATE ADVERSARIAL IMAGES
# ==========================================

correct_before = 0
correct_after = 0
processed = 0

mean = torch.tensor(
    (0.4914, 0.4822, 0.4465),
    device=device
).view(1, 3, 1, 1)

std = torch.tensor(
    (0.2470, 0.2435, 0.2616),
    device=device
).view(1, 3, 1, 1)

print("\nGenerating FGSM adversarial images...")

for batch_index, (images, labels) in enumerate(test_loader):

    if processed >= NUM_IMAGES:
        break

    remaining = NUM_IMAGES - processed

    images = images[:remaining].to(device)
    labels = labels[:remaining].to(device)

    images.requires_grad = True

    outputs = model(images)
    original_predictions = outputs.argmax(dim=1)

    correct_before += (
        original_predictions == labels
    ).sum().item()

    loss = nn.CrossEntropyLoss()(outputs, labels)

    model.zero_grad()
    loss.backward()

    gradient = images.grad.data

    adversarial_images = fgsm_attack(
        images, EPSILON, gradient
    )

    # Evaluate adversarial images
    with torch.no_grad():

        adversarial_normalized = (
            adversarial_images - mean
        ) / std

        adversarial_outputs = model(
            adversarial_normalized
        )

        adversarial_predictions = (
            adversarial_outputs.argmax(dim=1)
        )

    correct_after += (
        adversarial_predictions == labels
    ).sum().item()

    # Save adversarial images as PNG
    for i in range(images.size(0)):

        image_number = processed + i

        save_image(
            adversarial_images[i].detach().cpu(),
            os.path.join(
                OUTPUT_DIR,
                f"fgsm_{image_number}.png"
            )
        )

    processed += images.size(0)

    if batch_index % 5 == 0:
        print(
            f"Processed {processed}/{NUM_IMAGES} images",
            flush=True
        )


# ==========================================
# 6. DISPLAY RESULTS
# ==========================================

accuracy_before = (
    100 * correct_before / processed
)

accuracy_after = (
    100 * correct_after / processed
)

attack_success_rate = (
    100 * (correct_before - correct_after)
    / correct_before
    if correct_before > 0 else 0
)

print("\n====================================")
print("       FGSM ATTACK RESULTS")
print("====================================")

print("Images processed:", processed)

print(
    f"Accuracy before attack: {accuracy_before:.2f}%"
)

print(
    f"Accuracy after attack: {accuracy_after:.2f}%"
)

print(
    f"Attack success rate: {attack_success_rate:.2f}%"
)

print("Epsilon:", EPSILON)
print("Saved images:", OUTPUT_DIR)

print("\nFGSM ATTACK COMPLETED!")
