# ================================================
#   Indian Currency Detection - Live Camera
# ================================================

import cv2
import numpy as np
import pickle
import tensorflow as tf

IMG_SIZE = 128
CONFIDENCE_THRESHOLD = 70     # only show prediction above 70%

# -----------------------------------------------
# Load Model and Label Encoder
# -----------------------------------------------
print("Loading model...")
model = tf.keras.models.load_model("currency_model.h5")

with open("label_encoder.pkl", "rb") as f:
    le = pickle.load(f)

print(f"Model loaded successfully")
print(f"Classes : {le.classes_}")

# -----------------------------------------------
# Color for Each Denomination
# -----------------------------------------------
COLORS = {
    "10":   (255, 100,   0),
    "20":   (  0, 200, 100),
    "50":   (  0, 150, 255),
    "100":  (255,   0, 150),
    "200":  (  0, 255, 255),
    "500":  (255, 255,   0),
    "2000": (200,   0, 255),
}

# -----------------------------------------------
# Preprocess Frame for Model
# -----------------------------------------------
def preprocess(frame):
    img = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img / 255.0
    img = np.expand_dims(img, axis=0)    # (1, 128, 128, 3)
    return img

# -----------------------------------------------
# Draw Results on Frame
# -----------------------------------------------
def draw_overlay(frame, denomination, confidence):
    h, w = frame.shape[:2]
    color = COLORS.get(denomination, (0, 255, 0))

    # Center box — place note inside this
    box_x1, box_y1 = w // 4, h // 4
    box_x2, box_y2 = 3 * w // 4, 3 * h // 4
    cv2.rectangle(frame,
                  (box_x1, box_y1),
                  (box_x2, box_y2),
                  color, 3)
    cv2.putText(frame, "Place note inside box",
                (box_x1, box_y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    # Top black bar — shows denomination
    cv2.rectangle(frame, (0, 0), (w, 75), (0, 0, 0), -1)
    cv2.putText(frame, f"Rs. {denomination}",
                (20, 55),
                cv2.FONT_HERSHEY_SIMPLEX, 1.8, color, 3)

    # Confidence bar at bottom
    bar_width = int((confidence / 100) * 300)
    cv2.rectangle(frame, (20, h - 55), (320, h - 25), (50, 50, 50), -1)
    cv2.rectangle(frame, (20, h - 55), (20 + bar_width, h - 25), color, -1)
    cv2.putText(frame, f"Confidence: {confidence:.1f}%",
                (20, h - 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    # Bottom instruction text
    cv2.putText(frame, "Q = Quit  |  S = Screenshot",
                (20, h - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

    return frame

# -----------------------------------------------
# Draw Scanning Screen (low confidence)
# -----------------------------------------------
def draw_scanning(frame):
    h, w = frame.shape[:2]

    # Center box — grey color when scanning
    box_x1, box_y1 = w // 4, h // 4
    box_x2, box_y2 = 3 * w // 4, 3 * h // 4
    cv2.rectangle(frame,
                  (box_x1, box_y1),
                  (box_x2, box_y2),
                  (100, 100, 100), 2)

    # Scanning message
    cv2.putText(frame, "Scanning... Show currency clearly",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)

    cv2.putText(frame, "Q = Quit  |  S = Screenshot",
                (20, h - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

    return frame

# -----------------------------------------------
# Start Camera
# -----------------------------------------------
cap = cv2.VideoCapture(0)     # 0 = default webcam

if not cap.isOpened():
    print("Camera not found!")
    print("Make sure your webcam is connected.")
    exit()

print("Camera started!")
print("Show Indian currency note to camera")
print("Q = Quit  |  S = Screenshot")

screenshot_count = 0

while True:
    ret, frame = cap.read()

    if not ret:
        print("Failed to read from camera")
        break

    h, w = frame.shape[:2]

    # Crop center region of interest (ROI) for prediction
    roi = frame[h // 4 : 3 * h // 4,
                w // 4 : 3 * w // 4]

    # Preprocess and predict
    processed = preprocess(roi)
    predictions = model.predict(processed, verbose=0)

    confidence   = np.max(predictions) * 100
    pred_index   = np.argmax(predictions)
    denomination = le.classes_[pred_index]

    # Show result only if confidence is high enough
    if confidence >= CONFIDENCE_THRESHOLD:
        frame = draw_overlay(frame, denomination, confidence)
    else:
        frame = draw_scanning(frame)

    # Show the camera window
    cv2.imshow("Indian Currency Detector", frame)

    key = cv2.waitKey(1) & 0xFF

    # Q key = quit
    if key == ord("q"):
        print("Closing camera...")
        break

    # S key = save screenshot
    if key == ord("s"):
        filename = f"screenshot_{screenshot_count}.jpg"
        cv2.imwrite(filename, frame)
        print(f"Screenshot saved: {filename}")
        screenshot_count += 1

# Cleanup
cap.release()
cv2.destroyAllWindows()
print("Done!")