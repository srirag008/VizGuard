import tensorflow as tf
from tensorflow.keras import layers, models

def create_model(input_shape=(200, 200, 1), num_classes=6):
    """
    Builds a CNN model for defect classification.
    """
    model = models.Sequential([
        # Layer 1: Convolution (Extract features)
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
        layers.MaxPooling2D((2, 2)),

        # Layer 2: Convolution
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        
        # Layer 3: Convolution
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),

        # Flatten the 3D features to 1D vector
        layers.Flatten(),
        
        # Dense layers (Classification)
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.5), # Prevents overfitting
        
        # Output layer (6 neurons for 6 defect types)
        layers.Dense(num_classes, activation='softmax')
    ])

    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    
    return model

if __name__ == "__main__":
    # Test if the model builds correctly
    model = create_model()
    model.summary()