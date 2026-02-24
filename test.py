import tensorflow as tf
import matplotlib.pyplot as plt
import numpy as np
import random
import os
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# ===============================
# SETTINGS
# ===============================
IMG_SIZE = (224,224)
BATCH_SIZE = 16
MODEL_PATH = "best_model.h5"
DATASET_PATH = "datasets"
RESULT_DIR = "results"

os.makedirs(RESULT_DIR, exist_ok=True)

# ===============================
# LOAD MODEL
# ===============================
print("Loading model...")
model = tf.keras.models.load_model(MODEL_PATH)

# ===============================
# LOAD TEST DATA
# ===============================
test_datagen = ImageDataGenerator(rescale=1./255)

test_generator = test_datagen.flow_from_directory(
    DATASET_PATH,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary",
    shuffle=False
)

# ===============================
# EVALUATE MODEL
# ===============================
print("\nEvaluating model...")
loss, acc = model.evaluate(test_generator)

print("Test Accuracy:", acc)

# Save accuracy
with open(f"{RESULT_DIR}/metrics.txt", "w") as f:
    f.write(f"Test Accuracy: {acc}\n")

# ===============================
# PREDICTIONS
# ===============================
print("\nGenerating predictions...")

pred_probs = model.predict(test_generator)
preds = (pred_probs > 0.5).astype(int)

true_labels = test_generator.classes
class_names = list(test_generator.class_indices.keys())

# ===============================
# CLASSIFICATION REPORT
# ===============================
report = classification_report(true_labels, preds,
                               target_names=class_names)

print(report)

with open(f"{RESULT_DIR}/classification_report.txt", "w") as f:
    f.write(report)

# ===============================
# CONFUSION MATRIX
# ===============================
cm = confusion_matrix(true_labels, preds)

plt.figure(figsize=(5,4))
sns.heatmap(cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=class_names,
            yticklabels=class_names)

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.savefig(f"{RESULT_DIR}/confusion_matrix.png")
plt.close()

# ===============================
# SAVE SAMPLE PREDICTIONS
# ===============================
print("\nSaving sample predictions...")

filenames = test_generator.filepaths

for idx, i in enumerate(random.sample(range(len(filenames)),5)):

    img = tf.keras.utils.load_img(filenames[i], target_size=IMG_SIZE)
    img_array = tf.keras.utils.img_to_array(img)/255.0
    img_array = np.expand_dims(img_array,0)

    pred = model.predict(img_array, verbose=0)[0][0]

    label = "Dirty" if pred>0.5 else "Clean"
    confidence = pred if pred>0.5 else 1-pred

    plt.imshow(img)
    plt.title(f"{label} ({confidence*100:.2f}%)")
    plt.axis("off")

    plt.savefig(f"{RESULT_DIR}/prediction_{idx}.png")
    plt.close()

print("\n✅ All results saved inside 'results/' folder")