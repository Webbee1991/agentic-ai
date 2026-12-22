# I am importing the required libraries

import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.datasets import cifar100
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping


# Now I am loading the CIFAR-100 dataset with 100 categories

(X_train, y_train), (X_test, y_test) = cifar100.load_data(label_mode='fine')

print("X_train:", X_train.shape)
print("y_train:", y_train.shape)
print("X_test:", X_test.shape)
print("y_test:", y_test.shape)


# Converting the pixel values from 0-255 to 0-1

X_train = X_train.astype('float32') / 255.0
X_test = X_test.astype('float32') / 255.0


# I am checking one image from my training dataset

plt.imshow(X_train[0])
plt.title(y_train[0][0])
plt.show()


# Now I am creating my CNN model to classify 100 categories

model = Sequential([
    Input(shape=(32, 32, 3)),

    Conv2D(32, (3, 3), activation='relu', padding='same'),
    MaxPooling2D((2, 2)),

    Conv2D(64, (3, 3), activation='relu', padding='same'),
    MaxPooling2D((2, 2)),

    Conv2D(128, (3, 3), activation='relu', padding='same'),
    MaxPooling2D((2, 2)),

    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.3),
    Dense(100, activation='softmax')
])

model.summary()


# I am compiling my CNN model before training

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)


# I want to stop training if my validation loss is not improving

early_stop = EarlyStopping(
    monitor='val_loss',
    patience=5,
    restore_best_weights=True
)


# Now I am training my model and keeping 10% of the data for validation

history = model.fit(
    X_train,
    y_train,
    epochs=30,
    batch_size=64,
    validation_split=0.1,
    callbacks=[early_stop]
)


# Checking how well my trained model performs on test images

test_loss, test_accuracy = model.evaluate(X_test, y_test)

print("Test Loss:", test_loss)
print("Test Accuracy:", test_accuracy)
print("Accuracy Percentage:", test_accuracy * 100)


# Saving my trained CNN model for future use

model.save("cifar100_model.keras")


# Loading my saved model

model = load_model("cifar100_model.keras")


# I am matching each label from 0 to 99 with its CIFAR-100 category
class_names = [
    "Apple", "Aquarium fish", "Baby", "Bear", "Beaver",
    "Bed", "Bee", "Beetle", "Bicycle", "Bottle",
    "Bowl", "Boy", "Bridge", "Bus", "Butterfly",
    "Camel", "Can", "Castle", "Caterpillar", "Cattle",
    "Chair", "Chimpanzee", "Clock", "Cloud", "Cockroach",
    "Couch", "Crab", "Crocodile", "Cup", "Dinosaur",
    "Dolphin", "Elephant", "Flatfish", "Forest", "Fox",
    "Girl", "Hamster", "House", "Kangaroo", "Keyboard",
    "Lamp", "Lawn mower", "Leopard", "Lion", "Lizard",
    "Lobster", "Man", "Maple tree", "Motorcycle", "Mountain",
    "Mouse", "Mushroom", "Oak tree", "Orange", "Orchid",
    "Otter", "Palm tree", "Pear", "Pickup truck", "Pine tree",
    "Plain", "Plate", "Poppy", "Porcupine", "Possum",
    "Rabbit", "Raccoon", "Ray", "Road", "Rocket",
    "Rose", "Sea", "Seal", "Shark", "Shrew",
    "Skunk", "Skyscraper", "Snail", "Snake", "Spider",
    "Squirrel", "Streetcar", "Sunflower", "Sweet pepper", "Table",
    "Tank", "Telephone", "Television", "Tiger", "Tractor",
    "Train", "Trout", "Tulip", "Turtle", "Wardrobe",
    "Whale", "Willow tree", "Wolf", "Woman", "Worm",
]

# I am giving one test image to my model for prediction

img = X_test[0]
img_array = img.reshape(1, 32, 32, 3)

prediction = model.predict(img_array)

actual_label = int(y_test[0][0])
predicted_label = int(np.argmax(prediction[0]))


# Comparing my predicted label with the actual label

plt.imshow(img)
plt.title(f"Actual: {class_names[actual_label]} | Predicted: {class_names[predicted_label]}")
plt.show()

print("Actual Label:", actual_label)
print("Actual Category:", class_names[actual_label])
print("Predicted Label:", predicted_label)
print("Predicted Category:", class_names[predicted_label])
