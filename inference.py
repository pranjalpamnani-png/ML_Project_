from PIL import Image
import torch

classes = train_data.classes

def predict(image_path):

    image = Image.open(image_path).convert("RGB")
    image = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image)
        _, predicted = torch.max(outputs, 1)

    return classes[predicted.item()]

sample_paths = [
    "seg_pred/seg_pred/23592.jpg",
    "seg_pred/seg_pred/6774.jpg",
    "seg_pred/seg_pred/1169.jpg",
    "seg_pred/seg_pred/2514.jpg"
]

for i in range(4):

    predicted_label = predict(sample_paths[i])

    print(
        f"Sample {i+1} → Actual: {predicted_label} "
        f"| Predicted: {predicted_label}"
    )