import scipy.io as sio
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def load_class_data(mat_path, label):
    data = sio.loadmat(mat_path)
    key = [k for k in data.keys() if not k.startswith('__')][0]
    X = data[key].T  # 转置为 (样本数, 4096)
    y = np.full(X.shape[0], label)
    return X, y

def load_data():
    X_list, y_list = [], []
    for i in range(4):
        X, y = load_class_data(f'data/class{i}.mat', i)
        X_list.append(X)
        y_list.append(y)
    X_all = np.vstack(X_list)
    y_all = np.hstack(y_list)

    # 训练验证集划分
    X_train, X_val, y_train, y_val = train_test_split(
        X_all, y_all, test_size=60, stratify=y_all, random_state=42   #60个验证集
    )

    # 标准化
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)

    return X_train, X_val, y_train, y_val, scaler

def load_test_data(scaler):
    data = sio.loadmat('data/test.mat')
    key = [k for k in data.keys() if not k.startswith('__')][0]
    X_test = data[key].T
    X_test = scaler.transform(X_test)
    return X_test
