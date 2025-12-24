import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os
from model import create_model
import matplotlib.pyplot as plt

# Define paths
BASE_DIR = os.path.join('data', 'NEU-DET')
TRAIN_DIR = os.path.join(BASE_DIR, 'train', 'images')
VAL_DIR = os.path.join(BASE_DIR, 'validation', 'images')

# Parameters
IMG_SIZE = (200, 200)
BATCH_SIZE = 32
EPOCHS = 10  # How many times to cycle through the data

def train():
    print("Preparing Data Generators...")
    
    # 1. Setup Data Augmentation (Makes the model robust)
    train_datagen = ImageDataGenerator(
        rescale=1./255,  # Normalize pixel values
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        horizontal_flip=True
    )

    val_datagen = ImageDataGenerator(rescale=1./255)

    # 2. Load Images from Folders
    train_generator = train_datagen.flow_from_directory(
        TRAIN_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='sparse', # Returns 0, 1, 2... for classes
        color_mode='grayscale' # We use grayscale for surface defects
    )

    validation_generator = val_datagen.flow_from_directory(
        VAL_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='sparse',
        color_mode='grayscale'
    )

    # 3. Build Model
    print("Building Model...")
    # Note: We pass (200, 200, 1) because we are using grayscale
    model = create_model(input_shape=(200, 200, 1), num_classes=6)

    # 4. Train
    print("Starting Training (This may take a few minutes)...")
    history = model.fit(
        train_generator,
        epochs=EPOCHS,
        validation_data=validation_generator
    )

    # 5. Save the trained brain
    if not os.path.exists('models'):
        os.makedirs('models')
    
    save_path = os.path.join('models', 'defect_classifier.keras')
    model.save(save_path)
    print(f"Model saved to {save_path}")

    # 6. Plot Accuracy
    plt.plot(history.history['accuracy'], label='Training Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title('Training Progress')
    plt.ylabel('Accuracy')
    plt.xlabel('Epoch')
    plt.legend()
    plt.savefig('training_graph.png')
    print("Training graph saved as 'training_graph.png'")

if __name__ == "__main__":
    train()