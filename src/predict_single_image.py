# src/predict_image.py
import argparse
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image

def parse_args():
    parser = argparse.ArgumentParser(description="Predict single image class")
    parser.add_argument("--model", type=str, required=True, help="Path to trained .keras model")
    parser.add_argument("--labels", type=str, required=True, help="Path to labels.json")
    parser.add_argument("--img", type=str, required=True, help="Path to image")
    return parser.parse_args()

def main():
    args = parse_args()

    print(f"📥 Loading model: {args.model}")
    model = tf.keras.models.load_model(args.model)

    with open(args.labels, "r") as f:
        labels = json.load(f)

    img = image.load_img(args.img, target_size=(224, 224))
    x = image.img_to_array(img) / 255.0
    x = np.expand_dims(x, 0)

    preds = model.predict(x)[0]
    idx = int(np.argmax(preds))
    name = labels[str(idx)]
    conf = float(preds[idx]) * 100.0

    print(f"🖼️ Image: {args.img}")
    print(f"🔮 Prediction: {name}")
    print(f"📊 Confidence: {conf:.2f}%")

if __name__ == "__main__":
    main()
