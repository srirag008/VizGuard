import tensorflow as tf
import cv2
import numpy as np
import os
import time
import random

# Load the trained model
MODEL_PATH = os.path.join('models', 'defect_classifier.keras')
print(f"Loading model from {MODEL_PATH}...")
model = tf.keras.models.load_model(MODEL_PATH)

# Define the classes (must match the folder names order)
CLASSES = ['Crazing', 'Inclusion', 'Patches', 'Pitted', 'Rolled', 'Scratches']

# Path to test images
TEST_DIR = os.path.join('data', 'NEU-DET', 'validation', 'images')

def predict_frame(frame):
    # 1. Preprocess the frame for the AI
    # Resize to 200x200 (same as training)
    resized = cv2.resize(frame, (200, 200))
    # Convert to grayscale if it isn't already
    if len(resized.shape) == 3:
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    else:
        gray = resized
    
    # Normalize pixel values (0 to 1)
    norm_img = gray / 255.0
    
    # Add batch dimension (The model expects a batch of images, not just one)
    # Shape becomes (1, 200, 200, 1)
    input_data = np.expand_dims(norm_img, axis=0)
    input_data = np.expand_dims(input_data, axis=-1)

    # 2. Ask the AI to predict
    predictions = model.predict(input_data, verbose=0)
    
    # 3. Get the result
    class_idx = np.argmax(predictions[0])
    confidence = np.max(predictions[0])
    
    return CLASSES[class_idx], confidence

def run_simulation():
    print("Starting simulation... Press 'q' to quit.")
    
    # Get all validation images
    all_images = []
    for category in os.listdir(TEST_DIR):
        cat_path = os.path.join(TEST_DIR, category)
        if os.path.isdir(cat_path):
            for img_name in os.listdir(cat_path):
                all_images.append(os.path.join(cat_path, img_name))
    
    # Shuffle them to look like a random feed
    random.shuffle(all_images)

    for img_path in all_images:
        # Load image
        frame = cv2.imread(img_path)
        if frame is None: continue

        # Resize for display (make it bigger so we can see)
        display_frame = cv2.resize(frame, (600, 600))

        # --- AI DETECTION START ---
        start_time = time.time()
        label, conf = predict_frame(frame)
        end_time = time.time()
        # --------------------------

        # Calculate FPS (Frames Per Second) simulation
        fps = 1 / (end_time - start_time)

        # Draw the results on the screen
        # Green box if confidence is high, Red if low
        color = (0, 255, 0) if conf > 0.8 else (0, 0, 255)
        
        cv2.putText(display_frame, f"DETECTED: {label}", (20, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        cv2.putText(display_frame, f"Confidence: {conf*100:.1f}%", (20, 90), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
        cv2.putText(display_frame, f"Processing: {fps:.1f} FPS", (20, 550), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 255, 255), 1)

        # Show the window
        cv2.imshow('VizGuard - Real Time Defect Detection', display_frame)

        # Wait 2 seconds before showing the next image (to simulate a feed)
        # Press 'q' to break early
        if cv2.waitKey(2000) & 0xFF == ord('q'):
            break

    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_simulation()