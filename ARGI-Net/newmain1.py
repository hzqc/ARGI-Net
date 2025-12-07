import time

import numpy as np
import pandas as pd
import os

from scipy.cluster.hierarchy import weighted
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from new import ARGINet
import matplotlib.pyplot as plt

BATCH_SIZE = 32
EPOCHS = 100
CLASSES = ['jc', 'hd', 'zl']
class_to_idx = {'jc': 0, 'hd': 1, 'zl': 2}
OBJECTS = ['sponge', 'cube', 'apple', 'bottle', 'pear', 'orange', 'banana', 'watermelon', 'peach', 'cup']
DEVICE = torch.device('cpu')


class TactileDataset(Dataset):
    def __init__(self, data, labels, transform=None):
        self.data = data
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sample = self.data[idx]
        label = self.labels[idx]

        if self.transform:
            sample = self.transform(sample)

        return sample, torch.tensor(label, dtype=torch.long)

class DataAugmentation:
    def __call__(self, x):
        transform = transforms.Compose([
            transforms.RandomRotation(degrees=5),
            transforms.RandomAffine(degrees=0, scale=(0.9, 1.1)),
            transforms.ColorJitter(contrast=0.1),
            transforms.ToTensor()
        ])
        return transform(x)

# data load
def load_data(data_dir):
    samples, labels = [], []

    for obj in OBJECTS:
        for state in CLASSES:
            file_path = os.path.join(data_dir, f"{obj}_{state}.csv")
            if not os.path.exists(file_path):
                continue

            df = pd.read_csv(file_path, header=None)
            data = df.iloc[:, :].values

            data = data[~np.all(data == 0, axis=1)]

            sample = []
            for row in data:
                # [0,1]
                row = (row - row.min()) / (row.max() - row.min())

                if len(sample) == 30:
                    sample = np.array(sample)
                    samples.append(sample)
                    sample = []
                    idx = class_to_idx[state]
                    labels.append(idx)
                sample.append(row)

    return np.array(samples, dtype=np.float32), np.array(labels)


class FocalLoss(nn.Module):
    def __init__(self, gamma=2, weight=None):
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.weight = weight
        self.weight = torch.tensor(weight) if weight is not None else None

    def forward(self, inputs, targets):
        ce_loss = nn.CrossEntropyLoss(weight=self.weight)(inputs, targets)
        pt = torch.exp(-ce_loss)
        focal_loss = (1 - pt) ** self.gamma * ce_loss  # Focal Loss
        return focal_loss


def main():
    X, y = load_data('cmb_data')

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    train_dataset = TactileDataset(
        X_train, y_train,
        transform=transforms.Compose([transforms.ToTensor()])
    )

    val_dataset = TactileDataset(
        X_val, y_val,
        transform=transforms.Compose([transforms.ToTensor()])
    )

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0
    )

    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0
    )


    model = ARGINet(
        input_size=224,
        hidden_size=128 * 2,
        num_layers=1,
        num_classes=len(CLASSES),
        tsk_rule_num=15
    ).to(DEVICE)

    # model.load_state_dict(torch.load('best_model.pth', map_location=DEVICE))
    # criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    class_weights = torch.tensor([1.0, 0.7, 1.2])
    optimizer = optim.Adam(model.parameters(), lr=1e-4)

    best_acc = 0.0
    val_loss_his = []
    val_acc_his = []
    train_loss_his = []
    train_acc_his = []
    epoch_times = []

    early_stopping_patience = 100
    early_stopping_counter = 0
    best_loss = float("inf")
    val_acc = 0

    for epoch in range(EPOCHS):
        start_time = time.time()
        model.train()
        train_running_loss = 0.0
        val_running_loss = 0.0
        count = 0

        # gamma
        gamma_max = 2
        gamma_min = 0
        gamma_k = 0.5
        gamma_c = 0.7

        correct, total = 0, 0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(inputs)
            our_gamma = gamma_min + (gamma_max - gamma_min) * (1 - np.tanh(gamma_k * (val_acc - gamma_c))) / 2
            criterion = FocalLoss(gamma=our_gamma, weight=class_weights.to(DEVICE))
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_running_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            count += 1
            if count % 2 == 0:
                print(
                    f"Epoch {epoch + 1}/{EPOCHS} | progress:{count / len(train_loader) * 100:.0f} % |Loss: {loss :.4f} ")

        train_acc = correct / total
        train_acc_his.append(train_acc)
        train_loss_his.append(train_running_loss / len(train_loader))


        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
                outputs = model(inputs)
                loss = criterion(outputs, labels)

                val_running_loss += loss.item()

                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        val_acc = correct / total
        val_loss_his.append(val_running_loss / len(val_loader))
        val_acc_his.append(val_acc)

        if val_acc > best_acc:
            best_acc = val_acc
            early_stopping_counter = 0
            torch.save(model.state_dict(), f'model_97.94%.pth')
        else:
            early_stopping_counter += 1

        if early_stopping_counter >= early_stopping_patience:
            print("Early stopping triggered.")
            break

        print(f"Epoch {epoch + 1}/{EPOCHS} | Loss: {val_running_loss / len(val_loader):.4f} | Val Acc: {val_acc:.2%}")
        end_time = time.time()
        epoch_time = end_time - start_time
        epoch_times.append(epoch_time)
        print(f"\nEpoch Time: {epoch_time:.2f}")

    print(f"\nBest Validation Accuracy: {best_acc:.2%}")
    print(f"Average Time:{sum(epoch_times) / len(epoch_times):.2f}%")
    np.savez(f"model.npz", train_loss=train_loss_his, train_acc=train_acc_his, val_loss=val_loss_his,
             val_acc=val_acc_his)
    df = pd.DataFrame({
        'Epoch': list(range(1, len(train_loss_his) + 1)),
        'Train Loss': train_loss_his,
        'Train Accuracy': train_acc_his,
        'Val Loss': val_loss_his,
        'Val Accuracy': val_acc_his
    })
    df.to_csv(f"training_log_{best_acc:.2%}.xlsx", index=False, float_format="%.5f")


    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = ['Times New Roman']

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), dpi=100)

    # --- subfig1: Loss ---
    ax1.set_facecolor('#f0f0f0')
    ax1.grid(True, linestyle='--', linewidth=0.5, color='white')
    ax1.plot(range(1, len(train_loss_his) + 1), train_loss_his, 'o--', markersize=6, linewidth=1, label='Training Loss',
             color='#DAA520')
    ax1.plot(range(1, len(val_loss_his) + 1), val_loss_his, 'o--', markersize=6, linewidth=1, label='Validation Loss',
             color="#003377")
    ax1.set_ylabel('Loss', fontname='Times New Roman', fontsize=12)
    ax1.legend(prop={'family': 'Times New Roman'})

    # --- subfig2: Accuracy ---
    ax2.set_facecolor('#f0f0f0')
    ax2.grid(True, linestyle='--', linewidth=0.5, color='white')
    ax2.plot(range(1, len(train_acc_his) + 1), train_acc_his, 'o--', markersize=6, linewidth=1,
             label='Training Accuracy', color='#DAA520')
    ax2.plot(range(1, len(val_acc_his) + 1), val_acc_his, 'o--', markersize=6, linewidth=1, label='Validation Accuracy',
             color="#003377")
    ax2.set_xlabel('Epoch', fontname='Times New Roman', fontsize=12)
    ax2.set_ylabel('Accuracy', fontname='Times New Roman', fontsize=12)
    ax2.legend(prop={'family': 'Times New Roman'})

    plt.tight_layout()
    plt.savefig(f"lstm_resnet{best_acc:.2%}.svg", format='svg')
    plt.show()

    model.load_state_dict(torch.load('model_best.pth', map_location=DEVICE))
    model.eval()

    num_classes = len(CLASSES)
    conf_matrix = np.zeros((num_classes, num_classes), dtype=int)

    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            outputs = model(inputs)
            preds = torch.argmax(outputs, dim=1)
            for t, p in zip(labels.view(-1), preds.view(-1)):
                conf_matrix[t.item(), p.item()] += 1

    eps = 1e-7
    precision = np.zeros(num_classes)
    recall = np.zeros(num_classes)
    f1 = np.zeros(num_classes)

    for i in range(num_classes):
        tp = conf_matrix[i, i]
        fp = conf_matrix[:, i].sum() - tp
        fn = conf_matrix[i, :].sum() - tp

        precision[i] = tp / (tp + fp + eps)
        recall[i] = tp / (tp + fn + eps)
        f1[i] = 2 * precision[i] * recall[i] / (precision[i] + recall[i] + eps)

    accuracy = np.trace(conf_matrix) / conf_matrix.sum()
    macro_precision = precision.mean()
    macro_recall = recall.mean()
    macro_f1 = f1.mean()

    print("\n========== Per-Class Metrics ==========")
    for i, cls in enumerate(CLASSES):
        print(f"{cls:>3} | Precision: {precision[i]:.4f} | Recall: {recall[i]:.4f} | F1: {f1[i]:.4f}")
    print("\n========== Average Metrics ==========")
    print(f"Accuracy : {accuracy:.4f}")
    print(f"Macro Precision : {macro_precision:.4f}")
    print(f"Macro Recall    : {macro_recall:.4f}")
    print(f"Macro F1-Score  : {macro_f1:.4f}")
    print("=====================================")


if __name__ == "__main__":
    main()