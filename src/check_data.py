import os
import matplotlib.pyplot as plt
import cv2
import random

# Based on your screenshots, this should be the path
# We use relative paths so it works on any computer
DATA_DIR = os.path.join('data', 'NEU-DET', 'train', 'images')

def check_data():
    if not os.path.exists(DATA_DIR):
        print(f"ERROR: Can't find folder at {DATA_DIR}")
        print("Check if your 'data' folder is inside VizGuard and has 'NEU-DET' inside it.")
        return

    classes = os.listdir(DATA_DIR)
    print(f"Found {len(classes)} classes: {classes}")

    total_images = 0
    
    # Store one image from each class to show later
    sample_images = []

    for category in classes:
        folder_path = os.path.join(DATA_DIR, category)
        if not os.path.isdir(folder_path):
            continue
            
        images = os.listdir(folder_path)
        count = len(images)
        print(f" -> Class '{category}': {count} images")
        total_images += count

        # Pick a random image to display
        if count > 0:
            img_name = random.choice(images)
            img_path = os.path.join(folder_path, img_name)
            img = cv2.imread(img_path)
            if img is not None:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                sample_images.append((category, img))

    print(f"\nTotal Training Images Found: {total_images}")
    
    # Visual check: Plot one image from each class
    if sample_images:
        print("Opening visualization window...")
        plt.figure(figsize=(15, 5))
        for i, (name, img) in enumerate(sample_images):
            plt.subplot(1, len(sample_images), i+1)
            plt.imshow(img)
            plt.title(name)
            plt.axis('off')
        plt.tight_layout()
        plt.show()

if __name__ == "__main__":
    check_data()