
import numpy as np
import matplotlib.pyplot as plt
import torch

# ==========================================
# 1. Activation Functions
# ==========================================

def relu(x):
    return np.maximum(0, x)


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -500, 500)))


def softmax(x):
    exp_values = np.exp(x - np.max(x))
    return exp_values / np.sum(exp_values)


# ==========================================
# 2. Loss Functions
# ==========================================

def mse(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)


def cross_entropy(y_true, y_pred):
    epsilon = 1e-12
    y_pred = np.clip(y_pred, epsilon, 1 - epsilon)

    return -np.mean(
        y_true * np.log(y_pred) +
        (1 - y_true) * np.log(1 - y_pred)
    )


# Test activation and loss functions

print("Softmax:", np.round(
    softmax(np.array([2.0, 1.0, 0.1])), 3
))

print("ReLU:", relu(np.array([-2, 0, 3])))

print("Sigmoid:", sigmoid(np.array([-2, 0, 2])))

print("MSE:", mse(
    np.array([1, 0]),
    np.array([0.8, 0.2])
))

print("Cross Entropy:", cross_entropy(
    np.array([1, 0]),
    np.array([0.8, 0.2])
))


# ==========================================
# 3. XOR Dataset
# ==========================================

X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
], dtype=float)

y = np.array([
    [0],
    [1],
    [1],
    [0]
], dtype=float)


# ==========================================
# 4. Build Neural Network (2-4-1)
# ==========================================

np.random.seed(0)

# Input layer -> Hidden layer
W1 = np.random.randn(2, 4)
b1 = np.zeros((1, 4))

# Hidden layer -> Output layer
W2 = np.random.randn(4, 1)
b2 = np.zeros((1, 1))


# ==========================================
# 5. Training Function
# ==========================================

def train_network(learning_rate, epochs=5000):

    np.random.seed(0)

    W1 = np.random.randn(2, 4)
    b1 = np.zeros((1, 4))

    W2 = np.random.randn(4, 1)
    b2 = np.zeros((1, 1))

    losses = []

    for epoch in range(epochs):

        # Forward propagation

        z1 = np.dot(X, W1) + b1
        a1 = relu(z1)

        z2 = np.dot(a1, W2) + b2
        a2 = sigmoid(z2)

        # Calculate loss

        loss = cross_entropy(y, a2)
        losses.append(loss)

        # Backpropagation

        dz2 = (a2 - y) / len(X)

        dW2 = np.dot(a1.T, dz2)
        db2 = np.sum(dz2, axis=0, keepdims=True)

        da1 = np.dot(dz2, W2.T)

        dz1 = da1 * (z1 > 0)

        dW1 = np.dot(X.T, dz1)
        db1 = np.sum(dz1, axis=0, keepdims=True)

        # Gradient descent

        W1 -= learning_rate * dW1
        b1 -= learning_rate * db1

        W2 -= learning_rate * dW2
        b2 -= learning_rate * db2

    return losses, W1, b1, W2, b2


# ==========================================
# 6. Train with Different Learning Rates
# ==========================================

learning_rates = [0.01, 0.5, 5]

results = {}

for lr in learning_rates:

    losses, W1, b1, W2, b2 = train_network(lr)

    results[lr] = losses

    print("\nLearning Rate:", lr)
    print("Final Loss:", losses[-1])

    # Predictions for lr = 0.5
    if lr == 0.5:

        hidden = relu(np.dot(X, W1) + b1)

        output = sigmoid(np.dot(hidden, W2) + b2)

        print("XOR Predictions:",
              np.round(output.flatten(), 2))


# ==========================================
# 7. Plot Loss Curves
# ==========================================

plt.figure(figsize=(10, 6))

for lr in learning_rates:

    plt.plot(
        results[lr],
        label=f"Learning Rate = {lr}"
    )

plt.xlabel("Epochs")
plt.ylabel("Binary Cross Entropy Loss")

plt.title("XOR Neural Network Training")

plt.legend()
plt.grid(True)

plt.show()


# ==========================================
# 8. PyTorch Autograd
# ==========================================

w = torch.tensor(1.0, requires_grad=True)
b = torch.tensor(0.0, requires_grad=True)

x = 2.0
t = 10.0

# Loss calculation

loss = (w * x + b - t) ** 2

# Automatic differentiation

loss.backward()

print("\nPyTorch Autograd Results")

print("w.grad =", w.grad.item())
print("b.grad =", b.grad.item())
