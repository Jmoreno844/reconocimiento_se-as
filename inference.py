import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf
from collections import deque
import os

# --- 1. RE-IMPLEMENT THE EXACT SAME PRE-PROCESSING FUNCTIONS ---
# These should be identical to the ones in your notebook.


def normalize_landmarks(keypoints):
    """Normalizes landmarks based on shoulder position and distance."""
    arr = np.asarray(keypoints, dtype=np.float32).reshape(-1, 3)
    if arr.shape[0] <= 12:
        return arr.flatten()

    left_shoulder = arr[11]
    right_shoulder = arr[12]

    # Handle case where shoulders are not detected (all zeros)
    if np.all(left_shoulder == 0) or np.all(right_shoulder == 0):
        return arr.flatten()  # Return unnormalized if no reference

    midpoint = (left_shoulder + right_shoulder) / 2.0
    arr_centered = arr - midpoint

    shoulder_dist = float(np.linalg.norm(left_shoulder - right_shoulder))
    if shoulder_dist > 1e-6:
        arr_centered /= shoulder_dist

    return arr_centered.flatten()


# --- 2. SETUP MODEL AND CONSTANTS ---

# Constants from your training script
MAX_SEQ_LENGTH = 60
NUM_CLASSES = (
    20  # IMPORTANT: Change this to the actual number of classes you trained on
)
FEATURE_COUNT_BASE = 225  # 75 landmarks * 3 coordinates

# Load your trained model (replace with your model's actual path)
# Assuming you saved the best one, e.g., a TCN or Transformer model
try:
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(base_dir, "model.h5")
    model = tf.keras.models.load_model(model_path)
    print("Model loaded successfully.")
except Exception as e:
    print(f"Error loading model: {e}")
    exit()

# Create the label map from your training data using labels.txt
try:
    labels_path = os.path.join(base_dir, "labels.txt")
    with open(labels_path, "r", encoding="utf-8") as f:
        labels = [line.strip() for line in f.readlines() if line.strip()]
    if not labels:
        raise ValueError("labels.txt is empty")
    # Do not sort; preserve the exact order from labels.txt
    idx2label = {i: label for i, label in enumerate(labels)}
    NUM_CLASSES = len(labels)
    print(f"Loaded {NUM_CLASSES} labels from labels.txt")
except Exception as e:
    print(f"Error loading labels.txt: {e}")
    exit()

# --- 3. REAL-TIME INFERENCE SETUP ---

# Initialize MediaPipe
mp_pose = mp.solutions.pose
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils  # Added drawing utilities
pose = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)
hands = mp_hands.Hands(
    max_num_hands=2, min_detection_confidence=0.5, min_tracking_confidence=0.5
)

# Setup deque to store frame landmarks
sequence_buffer = deque(maxlen=MAX_SEQ_LENGTH)

# Initialize webcam
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

prediction_text = ""
prediction_confidence = 0.0

# Counter to track frames since last prediction
frames_since_prediction = 0
PREDICTION_INTERVAL = 30  # Predict every 30 frames

# Store the current predictions to keep them displayed
current_topk_display_lines = []

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Convert color and process with MediaPipe
    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image.flags.writeable = False
    pose_results = pose.process(image)
    hands_results = hands.process(image)
    image.flags.writeable = True
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    # Draw landmarks
    if pose_results.pose_landmarks:
        mp_drawing.draw_landmarks(
            image, pose_results.pose_landmarks, mp_pose.POSE_CONNECTIONS
        )
    if hands_results.multi_hand_landmarks:
        for hand_landmarks in hands_results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(image, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    # --- Landmark Extraction and Assembly ---
    keypoints = []
    # Pose
    if pose_results.pose_landmarks:
        keypoints.extend(
            [[lm.x, lm.y, lm.z] for lm in pose_results.pose_landmarks.landmark]
        )
    else:
        keypoints.extend([[0, 0, 0]] * 33)

    # Hands (ensure correct ordering: left, then right)
    left_hand, right_hand = [[0, 0, 0]] * 21, [[0, 0, 0]] * 21
    if hands_results.multi_hand_landmarks:
        for hand_landmarks, handedness in zip(
            hands_results.multi_hand_landmarks, hands_results.multi_handedness
        ):
            label = handedness.classification[0].label.lower()
            coords = [[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark]
            if label == "left":
                left_hand = coords
            elif label == "right":
                right_hand = coords

    keypoints.extend(left_hand)
    keypoints.extend(right_hand)

    # --- Normalization and Buffer Update ---
    normalized_landmarks = normalize_landmarks(keypoints)
    sequence_buffer.append(normalized_landmarks)

    # Increment frame counter
    frames_since_prediction += 1

    # --- Prediction ---
    # Only predict when buffer is full AND it's time for a new prediction
    if (
        len(sequence_buffer) == MAX_SEQ_LENGTH
        and frames_since_prediction >= PREDICTION_INTERVAL
    ):
        # Prepare the input tensor
        input_data_base = np.array(sequence_buffer)  # Shape: (60, 225)

        # Use base landmarks directly (no derivatives)
        input_tensor = np.expand_dims(input_data_base, axis=0)  # Shape: (1, 60, 225)

        # Make prediction
        predictions = model.predict(input_tensor, verbose=0)[0]

        # Get top-3 predictions
        top_k = min(3, len(predictions))
        top_indices = np.argsort(-predictions)[:top_k]
        current_topk_display_lines = [
            f"{idx2label[i]}: {float(predictions[i]) * 100:.1f}%" for i in top_indices
        ]

        # Reset the frame counter after prediction
        frames_since_prediction = 0

    # Display current predictions on the image (always show them if available)
    y0 = 30
    dy = 30
    for j, line in enumerate(current_topk_display_lines):
        cv2.putText(
            image,
            line,
            (10, y0 + j * dy),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )

    cv2.imshow("Sign Language Recognition", image)

    if cv2.waitKey(5) & 0xFF == 27:  # Press 'ESC' to exit
        break

# Cleanup
pose.close()
hands.close()
cap.release()
cv2.destroyAllWindows()
