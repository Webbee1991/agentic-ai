from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.datasets import cifar100

keras.backend.clear_session()
keras.utils.set_random_seed(42)

(X_train, y_train), (X_test, y_test) = cifar100.load_data(label_mode="fine")
y_train = y_train.reshape(-1)
y_test = y_test.reshape(-1)


class_names = [
    "Apple", "Aquarium Fish", "Baby", "Bear", "Beaver",
    "Bed", "Bee", "Beetle", "Bicycle", "Bottle",
    "Bowl", "Boy", "Bridge", "Bus", "Butterfly",
    "Camel", "Can", "Castle", "Caterpillar", "Cattle",
    "Chair", "Chimpanzee", "Clock", "Cloud", "Cockroach",
    "Couch", "Crab", "Crocodile", "Cup", "Dinosaur",
    "Dolphin", "Elephant", "Flatfish", "Forest", "Fox",
    "Girl", "Hamster", "House", "Kangaroo", "Keyboard",
    "Lamp", "Lawn Mower", "Leopard", "Lion", "Lizard",
    "Lobster", "Man", "Maple Tree", "Motorcycle", "Mountain",
    "Mouse", "Mushroom", "Oak Tree", "Orange", "Orchid",
    "Otter", "Palm Tree", "Pear", "Pickup Truck", "Pine Tree",
    "Plain", "Plate", "Poppy", "Porcupine", "Possum",
    "Rabbit", "Raccoon", "Ray", "Road", "Rocket",
    "Rose", "Sea", "Seal", "Shark", "Shrew",
    "Skunk", "Skyscraper", "Snail", "Snake", "Spider",
    "Squirrel", "Streetcar", "Sunflower", "Sweet Pepper", "Table",
    "Tank", "Telephone", "Television", "Tiger", "Tractor",
    "Train", "Trout", "Tulip", "Turtle", "Wardrobe",
    "Whale", "Willow Tree", "Wolf", "Woman", "Worm",
]


def conv_block(filters, dropout_rate):
    return keras.Sequential([
        layers.Conv2D(filters, 3, padding="same", use_bias=False),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.Conv2D(filters, 3, padding="same", use_bias=False),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.MaxPooling2D(pool_size=2),
        layers.Dropout(dropout_rate)
    ], name=f"block_{filters}")

model = keras.Sequential([
    keras.Input(shape=(32, 32, 3)),
    layers.Rescaling(1.0 / 255.0),
    layers.RandomFlip("horizontal"),
    layers.RandomTranslation(0.08, 0.08, interpolation="nearest"),

    conv_block(32, 0.10),
    conv_block(64, 0.15),
    conv_block(128, 0.20),

    layers.Conv2D(256, 3, padding="same", use_bias=False),
    layers.BatchNormalization(),
    layers.Activation("relu"),
    layers.GlobalAveragePooling2D(),
    layers.Dropout(0.30),
    layers.Dense(100, activation="softmax")
], name="fresh_cifar100")


model_file = "cifar100_fresh.keras"

if not Path(model_file).is_file():
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    callbacks = [
        keras.callbacks.ModelCheckpoint(
            model_file, monitor="val_accuracy", mode="max", save_best_only=True
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=3, min_lr=0.00001
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy", mode="max", patience=10
        )
    ]

    history = model.fit(
        X_train, y_train,
        validation_split=0.1,
        epochs=50,
        batch_size=64,
        callbacks=callbacks,
        verbose=2
    )

model = keras.models.load_model(model_file)


test_loss, test_accuracy = model.evaluate(X_test, y_test, batch_size=64, verbose=0)
print(f"Test accuracy: {test_accuracy:.2%}")


def show_prediction(index):
    if not 0 <= index < len(X_test):
        raise ValueError("Choose a test image from 0 to 9999.")

    scores = model.predict(X_test[index:index + 1], verbose=0)[0]
    actual = y_test[index]
    predicted = np.argmax(scores)

    plt.figure(figsize=(4, 4))
    plt.imshow(X_test[index], interpolation="nearest")
    plt.title(f"Actual: {class_names[actual]}\n"
              f"Predicted: {class_names[predicted]} ({scores[predicted]:.1%})")
    plt.axis("off")
    plt.show()


show_prediction(0)
