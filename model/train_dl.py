import torch
import torch.nn as nn
import torch.optim as optim
import joblib
import pandas as pd

from utils.preprocess import load_data, get_encoders
from model.dl_model import IDSDeepModel

# ---------------- LOAD DATA ----------------
X, y = load_data("data/Train_data.csv")

# convert to numpy (important)
X = X.values

# convert labels to binary (VERY IMPORTANT)
# anomaly = 1, normal = 0
y = (y == "attack").astype(int).values

# ---------------- CONVERT TO TENSORS ----------------
X = torch.tensor(X, dtype=torch.float32)
y = torch.tensor(y, dtype=torch.long)

# ---------------- MODEL ----------------
input_size = X.shape[1]
model = IDSDeepModel(input_size)

# ---------------- TRAINING SETUP ----------------
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# ---------------- TRAIN LOOP ----------------
epochs = 10

for epoch in range(epochs):
    model.train()

    optimizer.zero_grad()
    outputs = model(X)

    loss = criterion(outputs, y)
    loss.backward()
    optimizer.step()

    print(f"Epoch {epoch+1}/{epochs}, Loss: {loss.item():.4f}")

# ---------------- SAVE MODEL ----------------
torch.save(model.state_dict(), "model/dl_model.pth")

# ---------------- SAVE ENCODERS ----------------
encoders = get_encoders("data/Train_data.csv")
joblib.dump(encoders, "model/dl_encoders.pkl")

print("\n✅ Deep Learning model saved as model/dl_model.pth")
print("✅ Encoders saved as model/dl_encoders.pkl")