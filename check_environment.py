
import torch
import torchvision
import cv2
import numpy
import sklearn
import flask
import art

print("=" * 40)
print("       AI-SHIELD SYSTEM CHECK")
print("=" * 40)

print("PyTorch:", torch.__version__)
print("Torchvision:", torchvision.__version__)
print("OpenCV:", cv2.__version__)
print("NumPy:", numpy.__version__)
print("Scikit-learn:", sklearn.__version__)
print("Flask:", flask.__version__)
print("ART:", art.__version__)

print("-" * 40)

print("GPU Available:", torch.cuda.is_available())

print("AI-SHIELD environment ready!")

print("=" * 40)
