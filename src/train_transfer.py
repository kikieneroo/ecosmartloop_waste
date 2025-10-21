# src/train_transfer.py
import argparse, json
from pathlib import Path
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, CSVLogger


def build_model(num_classes, trainable=False, fine_tune_at=None):
    base_model = MobileNetV2(
        input_shape=(224, 224, 3),
        include_top=False,
        weights="imagenet"
    )
    
    # Freeze all layers by default
    base_model.trainable = trainable

    if fine_tune_at:
        # Unfreeze last `fine_tune_at` layers
        for layer in base_model.layers[-fine_tune_at:]:
            layer.trainable = True

    x = GlobalAveragePooling2D()(base_model.output)
    x = Dropout(0.3)(x)
    outputs = Dense(num_classes, activation="softmax")(x)

    return Model(inputs=base_model.input, outputs=outputs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Path to dataset folder with train/val/test")
    parser.add_argument("--out", required=True, help="Directory to save model + labels")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=32)
    args = parser.parse_args()

    data_dir = Path(args.data)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Data augmentation (lighter than before)
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        shear_range=0.1,
        zoom_range=0.1,
        horizontal_flip=True,
        brightness_range=[0.9, 1.1],
        fill_mode="nearest"
    )

    val_datagen = ImageDataGenerator(rescale=1./255)

    # Generators
    train_gen = train_datagen.flow_from_directory(
        data_dir / "train",
        target_size=(224, 224),
        batch_size=args.batch,
        class_mode="categorical"
    )

    val_gen = val_datagen.flow_from_directory(
        data_dir / "val",
        target_size=(224, 224),
        batch_size=args.batch,
        class_mode="categorical",
        shuffle=False
    )

    # Save class mapping
    labels = {str(v): k for k, v in train_gen.class_indices.items()}
    with open(out_dir / "labels.json", "w") as f:
        json.dump(labels, f)

    num_classes = len(labels)

    # --- Phase 1: Train only new top layers ---
    model = build_model(num_classes, trainable=False)
    model.compile(optimizer=Adam(1e-4), loss="categorical_crossentropy", metrics=["accuracy"])

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
        ModelCheckpoint(str(out_dir / "best_model_phase1.keras"), save_best_only=True, monitor="val_loss"),
        CSVLogger(str(out_dir / "training_phase1.csv"), append=True)
    ]

    model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=5,  # short warm-up
        callbacks=callbacks
    )

    # --- Phase 2: Fine-tune last 30 layers ---
    model = build_model(num_classes, trainable=True, fine_tune_at=30)
    model.compile(optimizer=Adam(1e-5), loss="categorical_crossentropy", metrics=["accuracy"])

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=7, restore_best_weights=True),
        ModelCheckpoint(str(out_dir / "best_model_phase2.keras"), save_best_only=True, monitor="val_loss"),
        CSVLogger(str(out_dir / "training_phase2.csv"), append=True)
    ]

    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=args.epochs,
        callbacks=callbacks
    )

    # Save final model
    model.save(out_dir / "transfer_model.keras")
    print(f"✅ Training complete. Final model saved at {out_dir}")


if __name__ == "__main__":
    main()
