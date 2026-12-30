from sklearn.datasets import load_digits
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

# 1. Load dataset of 8x8 handwritten digit images (0-9)
digits = load_digits()
X = digits.data  # Pixel values
y = digits.target  # Actual digit label

# 2. Split into training (80%) and testing (20%) sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. Build and train a Multi-Layer Perceptron (Neural Network)
mlp = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, random_state=42)
mlp.fit(X_train, y_train)

# 4. Evaluate the neural network on unseen test images
predictions = mlp.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

print(f"Neural Network Accuracy: {accuracy * 100:.1f}%")
