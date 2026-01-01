import torch
from torch.utils.data import DataLoader, Dataset
from models.cnn1d import CNN1D
from utils.data_loader import load_test_data
import joblib

class VibrationDataset(Dataset):
    def __init__(self, X):
        self.X = torch.tensor(X, dtype=torch.float32)

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        return self.X[idx].unsqueeze(0)

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CNN1D().to(device)
    model.load_state_dict(torch.load('vibration_cnn.pth', map_location=device))
    model.eval()

    scaler = joblib.load('scaler.save')
    X_test = load_test_data(scaler)

    test_dataset = VibrationDataset(X_test)
    test_loader = DataLoader(test_dataset, batch_size=1)

    predictions = []
    with torch.no_grad():
        for x in test_loader:
            x = x.to(device)
            pred = model(x).argmax(dim=1).item()
            predictions.append(pred)

    print("测试集预测类别：")
    print(predictions)

if __name__ == '__main__':
    main()
