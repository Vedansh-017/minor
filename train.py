import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from sklearn.utils import class_weight
import numpy as np
import matplotlib.pyplot as plt
import os
import json

# ===============================
# SETTINGS
# ===============================
IMG_SIZE = (224, 224)
BATCH_SIZE = 16
WARMUP_EPOCHS = 5
FINETUNE_EPOCHS = 20

TRAIN_PATH = "datasets/train"
TEST_PATH = "datasets/test"

os.makedirs("results", exist_ok=True)

# ===============================
# DATA AUGMENTATION
# ===============================
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=15,
    zoom_range=0.15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True,
    validation_split=0.2
)

test_datagen = ImageDataGenerator(rescale=1./255)

# ===============================
# LOAD DATA
# ===============================
train_generator = train_datagen.flow_from_directory(
    TRAIN_PATH,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary",
    subset="training"
)

val_generator = train_datagen.flow_from_directory(
    TRAIN_PATH,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary",
    subset="validation"
)

test_generator = test_datagen.flow_from_directory(
    TEST_PATH,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary",
    shuffle=False
)

# ===============================
# CLASS WEIGHTS (IMBALANCE FIX)
# ===============================
class_weights = class_weight.compute_class_weight(
    class_weight="balanced",
    classes=np.unique(train_generator.classes),
    y=train_generator.classes
)

class_weights = dict(enumerate(class_weights))
print("Class Weights:", class_weights)

# ===============================
# MODEL (TRANSFER LEARNING)
# ===============================
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(224,224,3),
    include_top=False,
    weights="imagenet"
)

# -------- PHASE 1 : FREEZE BACKBONE --------
base_model.trainable = False

x = base_model.output
x = layers.GlobalAveragePooling2D()(x)

x = layers.BatchNormalization()(x)

x = layers.Dense(64, activation="relu")(x)
x = layers.Dropout(0.3)(x)

x = layers.Dense(32, activation="relu")(x)
x = layers.Dropout(0.3)(x)

outputs = layers.Dense(1, activation="sigmoid")(x)

model = tf.keras.Model(base_model.input, outputs)

# ===============================
# COMPILE (WARMUP)
# ===============================
model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-4),
    loss=tf.keras.losses.BinaryCrossentropy(label_smoothing=0.1),
    metrics=["accuracy"]
)

model.summary()

# ===============================
# CALLBACKS
# ===============================
early_stop = EarlyStopping(
    monitor="val_loss",
    patience=6,
    restore_best_weights=True
)

checkpoint = ModelCheckpoint(
    "best_model.h5",
    monitor="val_accuracy",
    save_best_only=True
)

reduce_lr = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.3,
    patience=3,
    min_lr=1e-7,
    verbose=1
)

# ===============================
# ⭐ PHASE 1 — WARMUP TRAINING
# ===============================
print("\n🔥 Phase 1: Warmup Training")

history1 = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=WARMUP_EPOCHS,
    class_weight=class_weights,
    callbacks=[early_stop, checkpoint, reduce_lr]
)

# ===============================
# ⭐ PHASE 2 — FINE TUNING
# ===============================
print("\n🔥 Phase 2: Fine Tuning")

base_model.trainable = True

# Unfreeze only last layers
for layer in base_model.layers[:-15]:
    layer.trainable = False

# Freeze BatchNorm layers (important)
for layer in base_model.layers:
    if isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-5),
    loss=tf.keras.losses.BinaryCrossentropy(label_smoothing=0.1),
    metrics=["accuracy"]
)

history2 = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=FINETUNE_EPOCHS,
    class_weight=class_weights,
    callbacks=[early_stop, checkpoint, reduce_lr]
)

# ===============================
# MERGE HISTORY
# ===============================
history = {}
for k in history1.history.keys():
    history[k] = history1.history[k] + history2.history[k]

# ===============================
# FINAL METRICS
# ===============================
train_acc = history["accuracy"][-1]
val_acc = history["val_accuracy"][-1]
train_loss = history["loss"][-1]
val_loss = history["val_loss"][-1]

print("\n==============================")
print(f"Train Accuracy     : {train_acc:.4f}")
print(f"Validation Accuracy: {val_acc:.4f}")
print(f"Train Loss         : {train_loss:.4f}")
print(f"Validation Loss    : {val_loss:.4f}")
print("==============================")

# ===============================
# TEST EVALUATION
# ===============================
loss, test_acc = model.evaluate(test_generator)
print(f"\n✅ Test Accuracy: {test_acc:.4f}")

# ===============================
# SAVE MODEL
# ===============================
model.save("solar_panel_classifier.h5")

# ===============================
# SAVE TRAINING HISTORY
# ===============================
with open("results/history.json","w") as f:
    json.dump(history,f)

# ===============================
# PLOTS
# ===============================
plt.figure()
plt.plot(history["accuracy"])
plt.plot(history["val_accuracy"])
plt.legend(["Train","Validation"])
plt.title("Accuracy")
plt.savefig("results/accuracy.png")
plt.close()

plt.figure()
plt.plot(history["loss"])
plt.plot(history["val_loss"])
plt.legend(["Train","Validation"])
plt.title("Loss")
plt.savefig("results/loss.png")
plt.close()

print("\n✅ Training Complete")