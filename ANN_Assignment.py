import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.datasets import fashion_mnist
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Input, Flatten, Dense
from tensorflow.keras.preprocessing import image

# I am loading the fashion specific dataset
(X_train, y_train), (X_test, y_test) = fashion_mnist.load_data()

# Converting the pixel values from 0-255 to 0-1
X_train = X_train / 255.0
X_test = X_test / 255.0

# These are the category names for the numerical labels
class_names = [
    "T-shirt/Top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle Boot"
]

# Now I am creating the neural network
model = Sequential([
    Input(shape=(28, 28)),
    Flatten(),
    Dense(128, activation='relu'),
    Dense(64, activation='relu'),
    Dense(10, activation='softmax')
])

# I am compiling the model before training
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# Training the model with the training images and labels
model.fit(X_train, y_train, epochs=10)

# Checking how well my model performs on test images
test_loss, test_accuracy = model.evaluate(X_test, y_test)

print("Test Loss:", test_loss)
print("Test Accuracy:", test_accuracy)

# Saving my trained model for future use
model.save("fashion_model.keras")

# Loading my saved model
model = load_model("fashion_model.keras")

# Converting my new image into grayscale and resizing it
img = image.load_img("Shoephoto.jpeg",
                     color_mode="grayscale",
                     target_size=(28, 28))

# Preparing the new image in the same format as training images
img_array = image.img_to_array(img)
img_array = img_array / 255.0
img_array = img_array.reshape(1, 28, 28)

# Giving my new image to the trained model for prediction
prediction = model.predict(img_array)

# Taking the label with the highest probability
predicted_label = np.argmax(prediction)

predicted_category = class_names[predicted_label]

plt.imshow(img, cmap='gray')
plt.show()

print("Predicted Label:", predicted_label)
print("Predicted Category:", predicted_category)
