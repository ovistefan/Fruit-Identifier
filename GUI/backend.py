import io
import json
import os
import uuid
from datetime import datetime, timezone

import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from flask import Flask, request, jsonify
from flask_cors import CORS
from pymongo import MongoClient

backend = Flask(__name__)
CORS(backend)
MODEL_PATH = r"current_model.pth"
CLASS_NAMES_PATH = r"class_names.json"
NUM_CLASSES = 262
UPLOAD_DIR = "uploads"
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
with open(CLASS_NAMES_PATH, "r") as f:
    class_names = json.load(f)

os.makedirs(UPLOAD_DIR, exist_ok=True)
MONGODB_URI = os.environ.get("MONGODB_URI")
predictions_col = None
if MONGODB_URI:
    mongo_client = MongoClient(MONGODB_URI, serverSelectionTimeoutMS=3000)
    predictions_col = mongo_client["fruit_app"]["predictions"]
else:
    print("WARNING: MONGODB_URI not set. Predictions will not be saved.")


model = models.resnet50(weights=None)
model.fc = nn.Sequential(
    nn.Linear(2048, 1024),
    nn.BatchNorm1d(1024),
    nn.ReLU(inplace=True),
    nn.Dropout(0.5),

    nn.Linear(1024, 512),
    nn.BatchNorm1d(512),
    nn.ReLU(inplace=True),
    nn.Dropout(0.3),

    nn.Linear(512, NUM_CLASSES)
)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.to(device)
model.eval()


transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


def save_prediction(original_name, image_bytes, results):
    """Save the uploaded image to disk and the prediction to MongoDB.

    Returns the new document's id as a string, or None if saving failed.
    A database problem should never break the prediction itself.
    """
    if predictions_col is None:
        return None
    try:
        # Give the image a unique name so two uploads called "photo.jpg" don't collide.
        ext = os.path.splitext(original_name or "")[1].lower()
        if ext not in ALLOWED_EXTENSIONS:
            ext = ".jpg"
        saved_name = f"{uuid.uuid4().hex}{ext}"
        with open(os.path.join(UPLOAD_DIR, saved_name), "wb") as out:
            out.write(image_bytes)

        doc = {
            "original_filename": original_name,
            "saved_filename": saved_name,
            "created_at": datetime.now(timezone.utc),
            "top_guesses": results,  # [{"label": ..., "confidence": ...}, ...]
        }
        return str(predictions_col.insert_one(doc).inserted_id)
    except Exception as e:
        print(f"Could not save prediction: {e}")
        return None


@backend.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files["image"]
    image_bytes = file.read()  # read once so we can both classify and save it
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    input_tensor = transform(image).unsqueeze(0).to(device)  # add batch dimension

    with torch.no_grad():
        outputs = model(input_tensor)
        probs = torch.softmax(outputs, dim=1)
        top5_probs, top5_idx = torch.topk(probs, 5)

    results = [
        {"label": class_names[idx.item()], "confidence": round(prob.item() * 100, 2)}
        for prob, idx in zip(top5_probs[0], top5_idx[0])
    ]

    prediction_id = save_prediction(file.filename, image_bytes, results)

    return jsonify({"predictions": results, "prediction_id": prediction_id})


if __name__ == "__main__":
    backend.run(host="0.0.0.0", port=5000, debug=True)
