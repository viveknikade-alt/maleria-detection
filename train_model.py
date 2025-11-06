import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers, models
from tensorflow.keras.models import Model

# ----------- CONFIG -----------
IMG_HEIGHT = 64
IMG_WIDTH = 64
BATCH_SIZE = 32
EPOCHS = 20
DATA_DIR = 'cell_images'  # Folder with Parasitized/ and Uninfected/
AUTOENCODER_MODEL_FILENAME = 'malaria_autoencoder.h5'

# ----------- DATA LOADING (Unlabeled) -----------
print("[INFO] Loading and preprocessing data for autoencoder...")

datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.1
)

train_generator = datagen.flow_from_directory(
    DATA_DIR,
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    class_mode=None,  # ❌ No labels needed
    subset='training',
    shuffle=True,
    seed=42
)

val_generator = datagen.flow_from_directory(
    DATA_DIR,
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    class_mode=None,
    subset='validation',
    shuffle=True,
    seed=42
)

# ----------- AUTOENCODER MODEL -----------
print("[INFO] Building autoencoder model...")

input_img = layers.Input(shape=(IMG_HEIGHT, IMG_WIDTH, 3))

# Encoder
x = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(input_img)
x = layers.MaxPooling2D((2, 2), padding='same')(x)
x = layers.Conv2D(16, (3, 3), activation='relu', padding='same')(x)
encoded = layers.MaxPooling2D((2, 2), padding='same')(x)

# Decoder
x = layers.Conv2D(16, (3, 3), activation='relu', padding='same')(encoded)
x = layers.UpSampling2D((2, 2))(x)
x = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(x)
x = layers.UpSampling2D((2, 2))(x)
decoded = layers.Conv2D(3, (3, 3), activation='sigmoid', padding='same')(x)

autoencoder = Model(inputs=input_img, outputs=decoded)

autoencoder.compile(optimizer='adam', loss='mse')

# ----------- TRAINING -----------
print("[INFO] Training autoencoder model...")

# 🚨 FIX: Input = Target for Autoencoder
# Wrapper to yield (images, images)
def autoencoder_generator(generator):
    while True:
        batch = next(generator)
        yield batch, batch

# Training
autoencoder.fit(
    autoencoder_generator(train_generator),
    validation_data=autoencoder_generator(val_generator),
    epochs=EPOCHS,
    steps_per_epoch=len(train_generator),
    validation_steps=len(val_generator)
)


# ----------- SAVE MODEL -----------
print(f"[INFO] Saving autoencoder to '{AUTOENCODER_MODEL_FILENAME}'...")
autoencoder.save(AUTOENCODER_MODEL_FILENAME)
print("[INFO] Done.")
