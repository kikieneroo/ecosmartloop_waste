# src/evaluate.py
import argparse, os, json
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Path to trained model (.keras)")
    parser.add_argument("--data", required=True, help="Path to test dataset directory")
    parser.add_argument("--labels", required=True, help="Path to labels.json")
    parser.add_argument("--out", required=True, help="Output directory for reports/plots")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)

    # Load labels.json
    with open(args.labels, "r") as f:
        idx_to_name = json.load(f)   # e.g. {"0": "compost", "1": "landfill", ...}

    num_classes = len(idx_to_name)

    # Load model
    print(f"📥 Loading model from {args.model}")
    model = tf.keras.models.load_model(args.model)

    # Load test dataset
    test_ds = tf.keras.utils.image_dataset_from_directory(
        args.data,
        image_size=(224, 224),
        batch_size=32,
        shuffle=False
    )

    # Get predictions
    y_true = np.concatenate([y.numpy() for _, y in test_ds], axis=0)
    y_pred_probs = model.predict(test_ds)
    y_pred = np.argmax(y_pred_probs, axis=1)

    # Map numeric labels to class names
    target_names = [idx_to_name[str(i)] for i in range(num_classes)]

    # Classification Report
    rep = classification_report(y_true, y_pred, target_names=target_names, output_dict=True)
    pd.DataFrame(rep).transpose().to_csv(os.path.join(args.out, "classification_report.csv"))
    print("✅ Classification report saved!")

    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8,6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=target_names, yticklabels=target_names)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
    plt.savefig(os.path.join(args.out, "confusion_matrix.png"))
    plt.close()
    print("✅ Confusion matrix saved!")

if __name__ == "__main__":
    main()
