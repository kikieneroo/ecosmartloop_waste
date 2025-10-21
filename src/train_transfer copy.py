"""
train_transfer.py
-----------------
Train a MobileNetV2 transfer learning model for 4-bin classification:
(compost, landfill, recycle, unknown).
"""

import argparse, json, os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument('--data', required=True, help="Path with train/ and val/ subfolders")
parser.add_argument('--out', required=True, help="Output dir (will be created)")
parser.add_argument('--epochs', type=int, default=12)
parser.add_argument('--batch', type=int, default=32)
args = parser.parse_args()

os.makedirs(args.out, exist_ok=True)

IMG_SIZE = (224, 224)
train_dir = os.path.join(args.data, 'train')
val_dir = os.path.join(args.data, 'val')

# Data generators
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=12,
    width_shift_range=0.08,
    height_shift_range=0.08,
    shear_range=0.08,
    zoom_range=0.12,
    horizontal_flip=True,
    fill_mode='nearest'
)
val_datagen = ImageDataGenerator(rescale=1./255)

train_gen = train_datagen.flow_from_directory(
    train_dir, target_size=IMG_SIZE, batch_size=args.batch, class_mode='categorical'
)
val_gen = val_datagen.flow_from_directory(
    val_dir, target_size=IMG_SIZE, batch_size=args.batch, class_mode='categorical'
)

num_classes = train_gen.num_classes

# Build model
base = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224,224,3))
base.trainable = False  # freeze base initially

x = base.output
x = GlobalAveragePooling2D()(x)
x = Dropout(0.3)(x)
out = Dense(num_classes, activation='softmax')(x)
model = Model(inputs=base.input, outputs=out)

model.compile(optimizer=tf.keras.optimizers.Adam(1e-4),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# Callbacks
ckpt_path = os.path.join(args.out, "transfer_model.keras")
callbacks = [
    EarlyStopping(patience=3, restore_best_weights=True, monitor='val_accuracy'),
    ReduceLROnPlateau(patience=2, factor=0.5, min_lr=1e-6),
    ModelCheckpoint(ckpt_path, monitor='val_accuracy', save_best_only=True)
]

# Train head
hist = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=args.epochs,
    callbacks=callbacks
)

# Unfreeze some base layers to fine-tune
for layer in base.layers[-40:]:
    layer.trainable = True
model.compile(optimizer=tf.keras.optimizers.Adam(1e-5),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

hist2 = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=max(4, args.epochs//3),
    callbacks=callbacks
)

# Save final (best already saved via checkpoint)
# Save labels.json
labels = {str(v): k for k, v in train_gen.class_indices.items()}
with open(os.path.join(args.out, "labels.json"), "w") as f:
    json.dump(labels, f, indent=2)

# Plot training curves
def plot_history(h1, h2, out_png):
    acc = h1.history['accuracy'] + h2.history['accuracy']
    val_acc = h1.history['val_accuracy'] + h2.history['val_accuracy']
    loss = h1.history['loss'] + h2.history['loss']
    val_loss = h1.history['val_loss'] + h2.history['val_loss']
    plt.figure(figsize=(8,5))
    plt.plot(acc, label='train_acc')
    plt.plot(val_acc, label='val_acc')
    plt.plot(loss, label='train_loss')
    plt.plot(val_loss, label='val_loss')
    plt.legend(); plt.grid(True); plt.tight_layout()
    plt.savefig(out_png); plt.close()

plot_history(hist, hist2, os.path.join(args.out, "training_curves.png"))
print("✅ Training complete. Model + labels saved to:", args.out)
