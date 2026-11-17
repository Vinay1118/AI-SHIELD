
import sys
import torch
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image

MODEL_PATH = "models/deepfake_detector.pth"
IMAGE_SIZE = 160

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def main():
    if len(sys.argv) < 2:
        print("Usage: python deepfake/predict.py image_path")
        return

    image_path = sys.argv[1]

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    # Rebuild the ResNet18 architecture
    model = models.resnet18(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, 2)

    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(DEVICE)
    model.eval()

    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225]
        )
    ])

    image = Image.open(image_path).convert("RGB")
    image = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(image)
        probabilities = F.softmax(outputs, dim=1)[0]

        predicted_class = probabilities.argmax().item()
        confidence = probabilities[predicted_class].item() * 100

    classes = checkpoint.get("classes", ["Real", "Fake"])
    prediction = classes[predicted_class]

    validation_accuracy = checkpoint.get(
        "validation_accuracy", 0
    )

    print("\n========== DEEPFAKE DETECTION ==========")
    print("Image:", image_path)
    print("Prediction:", prediction.upper())
    print(f"Confidence: {confidence:.2f}%")
    print(
        f"Model validation accuracy: "
        f"{validation_accuracy:.2f}%"
    )
    print("========================================")


if __name__ == "__main__":
    main()
