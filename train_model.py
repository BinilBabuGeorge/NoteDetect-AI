# ================================================
#   Indian Currency Detection - Train Model
# ================================================

import cv2
import numpy as np
import os
import pickle
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical

IMG_SIZE = 128
DATA_DIR = "dataset/training"

images = []
labels = []

print("Loading images...")

for denomination in os.listdir(DATA_DIR):
    folder = os.path.join(DATA_DIR, denomination)
    if not os.path.isdir(folder):
        continue
    for img_file in os.listdir(folder):
        img_path = os.path.join(folder, img_file)
        img = cv2.imread(img_path)
        if img is None:
            continue
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        images.append(img)
        labels.append(denomination)

print(f"Total Images Loaded : {len(images)}")
print(f"Denominations Found : {set(labels)}")

# -----------------------------------------------
# Prepare Data
# -----------------------------------------------
x = np.array(images) / 255.0

le = LabelEncoder()
y_encoded = le.fit_transform(labels)
y = to_categorical(y_encoded)

# Save label encoder — needed in live_predict.py
with open("label_encoder.pkl", "wb") as f:
    pickle.dump(le, f)

print(f"Classes : {le.classes_}")
print(f"x shape : {x.shape}")
print(f"y shape : {y.shape}")

# -----------------------------------------------
# Train Test Split
# -----------------------------------------------
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42
)

print(f"Training images : {x_train.shape[0]}")
print(f"Testing images  : {x_test.shape[0]}")

# -----------------------------------------------
# Show Sample Images
# -----------------------------------------------
plt.figure(figsize=(12, 4))
for i in range(6):
    plt.subplot(1, 6, i+1)
    plt.imshow(x_train[i])
    plt.title(f"Rs.{le.classes_[np.argmax(y_train[i])]}")
    plt.axis("off")
plt.suptitle("Sample Currency Notes from Dataset")
plt.tight_layout()
plt.show()

# -----------------------------------------------
# Build CNN Model
# -----------------------------------------------
num_classes = len(le.classes_)

model = Sequential([

    # Block 1
    Conv2D(32, (3, 3), activation="relu",
           input_shape=(IMG_SIZE, IMG_SIZE, 3)),
    MaxPooling2D(2, 2),

    # Block 2
    Conv2D(64, (3, 3), activation="relu"),
    MaxPooling2D(2, 2),

    # Block 3
    Conv2D(128, (3, 3), activation="relu"),
    MaxPooling2D(2, 2),

    # Flatten and Dense
    Flatten(),
    Dense(128, activation="relu"),
    Dropout(0.5),
    Dense(num_classes, activation="softmax")
])

model.summary()

# -----------------------------------------------
# Compile and Train
# -----------------------------------------------
model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

history = model.fit(
    x_train, y_train,
    epochs=15,
    batch_size=32,
    validation_data=(x_test, y_test)
)

# -----------------------------------------------
# Evaluate
# -----------------------------------------------
loss, accuracy = model.evaluate(x_test, y_test)
print(f"\nTest Accuracy : {accuracy * 100:.2f}%")
print(f"Test Loss     : {loss:.4f}")

# -----------------------------------------------
# Plot Accuracy and Loss
# -----------------------------------------------
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history["accuracy"], label="Train Accuracy")
plt.plot(history.history["val_accuracy"], label="Val Accuracy")
plt.title("Model Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history["loss"], label="Train Loss")
plt.plot(history.history["val_loss"], label="Val Loss")
plt.title("Model Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()

plt.tight_layout()
plt.show()

# -----------------------------------------------
# Save Model
# -----------------------------------------------
model.save("currency_model.h5")
print("Model saved as currency_model.h5")
print("label_encoder.pkl saved")
print("Training complete — now run live_predict.py")