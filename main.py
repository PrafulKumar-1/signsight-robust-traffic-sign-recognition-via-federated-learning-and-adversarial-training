import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, losses, metrics
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelBinarizer
import matplotlib.pyplot as plt

# 1. Data Generation (Synthetic Traffic Sign Data)
def generate_synthetic_data(num_samples=1000, img_height=32, img_width=32, num_classes=5):
    """Generates synthetic traffic sign data."""
    X = np.random.rand(num_samples, img_height, img_width, 3)  # RGB images
    y = np.random.randint(0, num_classes, num_samples)
    return X, y

X, y = generate_synthetic_data()

# Convert labels to one-hot encoding
encoder = LabelBinarizer()
y = encoder.fit_transform(y)

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 2. Model Definition (Simple CNN)
def create_model(img_height=32, img_width=32, num_classes=5):
    """Creates a simple CNN model for traffic sign recognition."""
    model = models.Sequential([
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(img_height, img_width, 3)),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(64, activation='relu'),
        layers.Dense(num_classes, activation='softmax')
    ])
    return model

model = create_model()

# 3. Federated Learning Simulation (Simplified)
def federated_learning_simulation(model, X_train, y_train, num_clients=3, epochs=2):
    """Simulates federated learning by dividing data among clients."""
    client_data_size = len(X_train) // num_clients
    client_models = []

    for i in range(num_clients):
        X_client = X_train[i * client_data_size: (i + 1) * client_data_size]
        y_client = y_train[i * client_data_size: (i + 1) * client_data_size]

        client_model = create_model() # Each client starts with a fresh model
        client_model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
        client_model.fit(X_client, y_client, epochs=epochs, verbose=0) # Train locally
        client_models.append(client_model)

    # Aggregate model weights (simple averaging)
    aggregated_weights = []
    for i in range(len(model.get_weights())):
        layer_weights = np.array([client.get_weights()[i] for client in client_models])
        aggregated_weights.append(np.mean(layer_weights, axis=0))

    model.set_weights(aggregated_weights)
    return model

# Simulate Federated Learning
federated_model = federated_learning_simulation(model, X_train, y_train)

# 4. Adversarial Training (Simplified)
def create_adversarial_pattern(model, input_image, targeted_label):
    """Generates an adversarial pattern using the Fast Gradient Sign Method (FGSM)."""
    input_image = tf.convert_to_tensor(input_image)
    with tf.GradientTape() as tape:
        tape.watch(input_image)
        prediction = model(input_image)
        loss = losses.categorical_crossentropy(targeted_label, prediction)

    gradient = tape.gradient(loss, input_image)
    signed_grad = tf.sign(gradient)
    return signed_grad

def adversarial_training(model, X_train, y_train, epsilon=0.1, epochs=1):
    """Performs adversarial training."""
    for epoch in range(epochs):
        for i in range(len(X_train)):
            image = X_train[i:i+1]
            label = y_train[i:i+1]

            # Generate adversarial pattern
            perturbations = create_adversarial_pattern(model, image, label)
            adversarial_example = image + epsilon * perturbations

            # Clip the values to be within the valid range
            adversarial_example = tf.clip_by_value(adversarial_example, 0, 1)

            # Train on the adversarial example
            model.train_on_batch(adversarial_example, label)
    return model

# Perform Adversarial Training
adversarially_trained_model = adversarial_training(federated_model, X_train, y_train)

# 5. Evaluation
# Compile the adversarially trained model
adversarially_trained_model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

_, accuracy = adversarially_trained_model.evaluate(X_test, y_test, verbose=0)
print(f"Accuracy after adversarial training: {accuracy}")

# Evaluate the original model (before adversarial training)
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
_, original_accuracy = model.evaluate(X_test, y_test, verbose=0)
print(f"Original Accuracy (before adversarial training): {original_accuracy}")

# 6. Visualization (Optional)
# Example: Displaying a few test images and their predictions
num_display = 5
plt.figure(figsize=(10, 4))
for i in range(num_display):
    plt.subplot(1, num_display, i+1)
    plt.imshow(X_test[i])
    plt.title(f"True: {np.argmax(y_test[i])}\nPredicted: {np.argmax(adversarially_trained_model.predict(X_test[i:i+1])[0])}")
    plt.axis('off')
plt.tight_layout()
plt.show()