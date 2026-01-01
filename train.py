import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from models.cnn1d import CNN1D
from utils.data_loader import load_data
import joblib


class VibrationDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx].unsqueeze(0), self.y[idx]  # (1, 4096), label

def evaluate(model, loader, device):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            pred = model(x).argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.size(0)
    return correct / total

def main():
    X_train, X_val, y_train, y_val, scaler = load_data()

    train_dataset = VibrationDataset(X_train, y_train)
    val_dataset = VibrationDataset(X_val, y_val)

    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CNN1D().to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    epochs = 50
    for epoch in range(epochs):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()

        val_acc = evaluate(model, val_loader, device)
        print(f"Epoch {epoch+1}/{epochs}, Validation Accuracy: {val_acc:.4f}")

    # 训练结束保存模型
    torch.save(model.state_dict(), 'vibration_cnn.pth')
    joblib.dump(scaler, 'scaler.save')   #保存标准化参数，test.py直接用

if __name__ == '__main__':
    main()
