from flask import Flask, request, jsonify
from PIL import Image
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torchvision import models

app = Flask(__name__)

device = torch.device("cpu")

classes = ["buildings", "forest", "glacier", "mountain", "sea", "street"]

model = models.resnet18(weights=None)

model.fc = nn.Linear(model.fc.in_features, len(classes))

model.load_state_dict(torch.load("model.pth", map_location=device))
model.to(device)
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

def predict(image):

    image = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image)
        _, predicted = torch.max(outputs, 1)

    return classes[predicted.item()]

@app.route("/predict", methods=["POST"])
def predict_api():

    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"})

    file = request.files["file"]
    image = Image.open(file).convert("RGB")

    result = predict(image)

    return jsonify({"prediction": result})

if __name__ == "__main__":
    app.run(debug=True)