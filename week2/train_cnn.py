"""Week 2: CNN on MNIST.
Two conv layers + max pooling + linear head. Trained 5 epochs with Adam.
Final test accuracy: 99.09%. Saves accuracy_curve.png and mnist_cnn.pth.
"""

# ---- 1. Setup and data ----

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,)),
])

train_data = datasets.MNIST(root="data", train=True, download=True, transform=transform)
test_data = datasets.MNIST(root="data", train=False, download=True, transform=transform)

train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
test_loader = DataLoader(test_data, batch_size=1000, shuffle=False)

x, y = next(iter(train_loader))
print("Batch shape:", x.shape)
print("Number of train batches:", len(train_loader))


# ---- 2. Model ----

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.fc = nn.Linear(64 * 7 * 7, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))   # [B,1,28,28]  -> [B,32,14,14]
        x = self.pool(F.relu(self.conv2(x)))   # [B,32,14,14] -> [B,64,7,7]
        x = x.flatten(1)                       # [B,64,7,7]   -> [B,3136]
        return self.fc(x)                      # [B,3136]     -> [B,10]

model = CNN().to(device)
print(model)

out = model(x.to(device))
print("Output shape:", out.shape)
print("Number of parameters:", sum(p.numel() for p in model.parameters()))


# ---- 3. Training (tracks train/test accuracy per epoch) ----

loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

def evaluate(loader):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            correct += (model(xb).argmax(dim=1) == yb).sum().item()
            total += yb.size(0)
    return correct / total

epochs = 5
train_acc_history, test_acc_history = [], []

for epoch in range(1, epochs + 1):
    model.train()
    correct, total = 0, 0
    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)

        optimizer.zero_grad()
        out = model(xb)
        loss = loss_fn(out, yb)
        loss.backward()
        optimizer.step()

        correct += (out.argmax(dim=1) == yb).sum().item()
        total += yb.size(0)

    train_acc = correct / total
    test_acc = evaluate(test_loader)
    train_acc_history.append(train_acc)
    test_acc_history.append(test_acc)
    print(f"Epoch {epoch} | train acc {train_acc:.4f} | test acc {test_acc:.4f}")
    
    
# ---- 4. Accuracy curve ----
    
epochs_range = range(1, epochs + 1)

plt.figure(figsize=(7, 4))
plt.plot(epochs_range, train_acc_history, marker="o", label="Train accuracy")
plt.plot(epochs_range, test_acc_history, marker="o", label="Test accuracy")
plt.axhline(0.98, color="gray", linestyle="--", label="98% target")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("CNN accuracy per epoch (MNIST)")
plt.xticks(list(epochs_range))
plt.legend()
plt.grid(alpha=0.3)
plt.savefig("accuracy_curve.png", dpi=150, bbox_inches="tight")
plt.show()

print(f"Final test accuracy: {test_acc_history[-1]*100:.2f}%")


# ---- 5. Save weights and verify reload ----

torch.save(model.state_dict(), "mnist_cnn.pth")

# Check that the saved weights load back and give the same accuracy
check_model = CNN().to(device)
check_model.load_state_dict(torch.load("mnist_cnn.pth", map_location=device))
model = check_model          # evaluate() uses the global name "model"
print(f"Reloaded model test accuracy: {evaluate(test_loader)*100:.2f}%")