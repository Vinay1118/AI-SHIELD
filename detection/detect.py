
import sys
import torch
import torch.nn as nn
from torchvision.models import resnet18
from torchvision import transforms
from PIL import Image

print("AI-SHIELD - Adversarial Image Detection")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Build model
model = resnet18(weights=None)
model.conv1 = nn.Conv2d(
    3, 64, kernel_size=3, stride=1, padding=1, bias=False
)
model.maxpool = nn.Identity()
model.fc = nn.Linear(model.fc.in_features, 2)

# Load trained detector
checkpoint = torch.load(
    "models/adversarial_detector.pth",
    map_location=DEVICE,
    weights_only=False
)

model.load_state_dict(checkpoint["model_state_dict"])
model.to(DEVICE)
model.eval()

classes = checkpoint["classes"]

transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor()
])

def detect_image(image_path):
    try:
        image = Image.open(image_path).convert("RGB")
        image = transform(image).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            outputs = model(image)
            probabilities = torch.softmax(outputs, dim=1)[0]

            predicted_index = probabilities.argmax().item()
            confidence = probabilities[predicted_index].item() * 100

        print("\n========== DETECTION RESULT ==========")
        print("Image:", image_path)
        print("Prediction:", classes[predicted_index])
        print(f"Confidence: {confidence:.2f}%")
        print("======================================")

    except Exception as error:
        print("Error:", error)

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("\nUsage:")
        print("python detection/detect.py path/to/image.png")
    else:
        detect_image(sys.argv[1])
