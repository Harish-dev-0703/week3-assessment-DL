
import copy
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from torch.utils.data import Dataset, DataLoader
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


# ==========================================
# 1. Load Breast Cancer Dataset
# ==========================================

data = load_breast_cancer()

X = data.data
y = data.target

print("Dataset Shape:", X.shape)
print("Target Shape:", y.shape)


# ==========================================
# 2. Split and Scale Dataset
# ==========================================

X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)


# ==========================================
# 3. Create Custom CsvDataset Class
# ==========================================

class CsvDataset(Dataset):

    def __init__(self, X, y):

        self.X = torch.tensor(
            X, dtype=torch.float32
        )

        self.y = torch.tensor(
            y, dtype=torch.float32
        ).reshape(-1, 1)

    def __len__(self):

        return len(self.X)

    def __getitem__(self, index):

        return self.X[index], self.y[index]


train_dataset = CsvDataset(X_train, y_train)
val_dataset = CsvDataset(X_val, y_val)


# ==========================================
# 4. Create DataLoaders
# ==========================================

train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=32,
    shuffle=False
)


# ==========================================
# 5. Build MLP Neural Network
# ==========================================

class MLP(nn.Module):

    def __init__(self):

        super(MLP, self).__init__()

        self.network = nn.Sequential(

            nn.Linear(30, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(32, 1)
        )

    def forward(self, x):

        return self.network(x)


model = MLP()

# Count trainable parameters

params = sum(
    p.numel() for p in model.parameters()
    if p.requires_grad
)

print("\nTotal Parameters:", params)


# ==========================================
# 6. Loss Function and Optimizer
# ==========================================

criterion = nn.BCEWithLogitsLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)


# ==========================================
# 7. Training and Validation
# ==========================================

epochs = 40
patience = 8

best_val_accuracy = 0
best_epoch = 0
best_loss = float("inf")

counter = 0

train_losses = []
val_accuracies = []

best_weights = None

for epoch in range(epochs):

    # Training mode
    model.train()

    running_loss = 0

    for inputs, labels in train_loader:

        # 1. Zero gradients
        optimizer.zero_grad()

        # 2. Forward pass
        outputs = model(inputs)

        # 3. Calculate loss
        loss = criterion(outputs, labels)

        # 4. Backward pass
        loss.backward()

        # 5. Update weights
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)

    epoch_loss = running_loss / len(train_dataset)

    train_losses.append(epoch_loss)


    # ======================================
    # Validation
    # ======================================

    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():

        for inputs, labels in val_loader:

            outputs = model(inputs)

            predictions = (
                torch.sigmoid(outputs) >= 0.5
            ).float()

            correct += (predictions == labels).sum().item()

            total += labels.size(0)

    val_accuracy = correct / total

    val_accuracies.append(val_accuracy)

    print(
        f"Epoch [{epoch + 1}/{epochs}] "
        f"Loss: {epoch_loss:.4f} "
        f"Val Accuracy: {val_accuracy:.4f}"
    )


    # ======================================
    # Early Stopping
    # ======================================

    if val_accuracy > best_val_accuracy:

        best_val_accuracy = val_accuracy
        best_epoch = epoch + 1

        best_weights = copy.deepcopy(
            model.state_dict()
        )

        counter = 0

    else:

        counter += 1

    if counter >= patience:

        print("\nEarly stopping triggered!")

        break


# ==========================================
# 8. Load Best Model Weights
# ==========================================

model.load_state_dict(best_weights)

model.eval()

print("\nBest Validation Accuracy:",
      round(best_val_accuracy, 4))

print("Best Epoch:", best_epoch)


# ==========================================
# 9. Save Model State Dictionary
# ==========================================

torch.save(
    model.state_dict(),
    "breast_cancer_model.pth"
)

print("\nModel saved successfully!")


# ==========================================
# 10. Load into a New Model
# ==========================================

new_model = MLP()

new_model.load_state_dict(
    torch.load(
        "breast_cancer_model.pth",
        map_location="cpu",
        weights_only=True
    )
)

new_model.eval()


# ==========================================
# 11. Check Reloaded Model Accuracy
# ==========================================

correct = 0
total = 0

with torch.no_grad():

    for inputs, labels in val_loader:

        outputs = new_model(inputs)

        predictions = (
            torch.sigmoid(outputs) >= 0.5
        ).float()

        correct += (predictions == labels).sum().item()

        total += labels.size(0)

reloaded_accuracy = correct / total

print(
    "Reloaded Model Accuracy:",
    round(reloaded_accuracy, 4)
)

print(
    "Accuracy Identical:",
    reloaded_accuracy == best_val_accuracy
)


# ==========================================
# 12. Compare with Logistic Regression
# ==========================================

lr_model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

lr_model.fit(X_train, y_train)

lr_predictions = lr_model.predict(X_val)

lr_accuracy = accuracy_score(
    y_val,
    lr_predictions
)

print("\nModel Comparison")

print(
    "PyTorch MLP Accuracy:",
    round(best_val_accuracy, 4)
)

print(
    "Logistic Regression Accuracy:",
    round(lr_accuracy, 4)
)


# ==========================================
# 13. Plot Training Loss
# ==========================================

plt.figure(figsize=(8, 5))

plt.plot(
    train_losses,
    label="Training Loss"
)

plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.title("MLP Training Loss")

plt.legend()
plt.grid(True)

plt.show()


# ==========================================
# 14. Plot Validation Accuracy
# ==========================================

plt.figure(figsize=(8, 5))

plt.plot(
    val_accuracies,
    label="Validation Accuracy"
)

plt.xlabel("Epoch")
plt.ylabel("Accuracy")

plt.title("MLP Validation Accuracy")

plt.legend()
plt.grid(True)

plt.show()
