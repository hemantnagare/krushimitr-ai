# train.py
import os
import json
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping

# Adjust paths
TRAIN_DIR = "dataset/train"
VAL_DIR = "dataset/val"
SAVE_MODEL = "krushimitr_model.h5"
LABELS_JSON = "labels.json"

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 12
LEARNING_RATE = 1e-4

def main():
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.1,
        height_shift_range=0.1,
        shear_range=0.1,
        zoom_range=0.1,
        horizontal_flip=True,
        fill_mode="nearest"
    )
    val_datagen = ImageDataGenerator(rescale=1./255)

    train_gen = train_datagen.flow_from_directory(
        TRAIN_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        shuffle=True
    )
    val_gen = val_datagen.flow_from_directory(
        VAL_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        shuffle=False
    )

    # Save labels -> index mapping
    labels = {v: k for k, v in train_gen.class_indices.items()}
    with open(LABELS_JSON, "w") as f:
        json.dump(labels, f, indent=2)
    print("Saved labels:", labels)

    # Base model
    base = MobileNetV2(weights="imagenet", include_top=False, input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
    x = base.output
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.3)(x)
    x = Dense(128, activation="relu")(x)
    outputs = Dense(len(labels), activation="softmax")(x)

    model = Model(inputs=base.input, outputs=outputs)

    # Freeze base layers initially
    for layer in base.layers:
        layer.trainable = False

    model.compile(optimizer=Adam(learning_rate=LEARNING_RATE), loss="categorical_crossentropy", metrics=["accuracy"])
    model.summary()

    callbacks = [
        ModelCheckpoint(SAVE_MODEL, monitor="val_accuracy", save_best_only=True, verbose=1),
        EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True)
    ]

    model.fit(
        train_gen,
        epochs=EPOCHS,
        validation_data=val_gen,
        callbacks=callbacks
    )

    # Optionally unfreeze some layers and fine-tune
    for layer in base.layers[-30:]:
        layer.trainable = True
    model.compile(optimizer=Adam(learning_rate=1e-5), loss="categorical_crossentropy", metrics=["accuracy"])
    model.fit(
        train_gen,
        epochs=5,
        validation_data=val_gen,
        callbacks=callbacks
    )

    model.save(SAVE_MODEL)
    print("Model saved to", SAVE_MODEL)

if __name__ == "__main__":
    main()
