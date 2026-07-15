import pandas as pd
from sklearn.metrics import f1_score
import torch.nn.functional as F
import torch
from torch.utils.data import DataLoader
from torch.optim import Adam
from tqdm import tqdm

from model import Model
from dataset import MyDataset, DatasetInfo


def data_loader(dataset_info: DatasetInfo, split: str, batch_size: int):
    X = MyDataset(dataset_info.get_split(split))

    loader = DataLoader(X, batch_size=batch_size, shuffle=True)

    return loader


def train(model: Model, loader: DataLoader, optimizer, device):
    model.train()

    total_loss = 0

    for data, target in tqdm(loader, leave=False):
        target = target.to(device)
        output = model(data)

        batch_loss = F.nll_loss(output, target, reduction="sum")
        optimizer.zero_grad()
        batch_loss.backward()

        optimizer.step()
        total_loss += batch_loss.item()

    mean_loss = total_loss / len(loader.dataset)

    return mean_loss


from sklearn.metrics import f1_score

@torch.no_grad()
def test(model: Model, loader: DataLoader, device):
    model.eval()

    correct = 0
    total_loss = 0
    all_preds = []
    all_targets = []

    for data, target in tqdm(loader, leave=False):
        target = target.to(device)
        output = model(data)

        batch_loss = F.nll_loss(output, target, reduction="sum").item()
        total_loss += batch_loss

        pred = output.argmax(dim=1, keepdim=True)
        correct += pred.eq(target.view_as(pred)).sum().item()

        all_preds.append(pred.view(-1).cpu())
        all_targets.append(target.view(-1).cpu())

    mean_loss = total_loss / len(loader.dataset)
    accuracy = correct / len(loader.dataset)

    all_preds = torch.cat(all_preds).numpy()
    all_targets = torch.cat(all_targets).numpy()
    macro_f1 = f1_score(all_targets, all_preds, average="macro")

    return mean_loss, accuracy, macro_f1


def loop(model: Model, dataset_info: DatasetInfo, val: bool, epochs: int, batch_size: int, lr: float, device):
    train_loader = data_loader(dataset_info, "train", batch_size)
    test_loader = data_loader(dataset_info, "val" if val else "test", batch_size)

    optimizer = Adam(model.parameters(), lr=lr, weight_decay=1e-5)

    headers = [
        f"\n{'Epoch':10}",
        f"{'L-Train':10}",
        f"{'L-Test':10}",
        f"{'Accuracy':10}",
        f"{'Macro-F1':10}"
    ]
    print(" ".join(headers))

    best_val_loss = float("inf")
    best_accuracy = 0
    best_macrof1 = 0
    best_model = None
    best_epoch = 0
    for epoch in range(epochs):
        train_loss = train(model, train_loader, optimizer, device)
        test_loss, accuracy, macro_f1 = test(model, test_loader, device)

        if test_loss < best_val_loss:
            best_val_loss = test_loss
            best_model = model
            best_accuracy = accuracy
            best_macrof1 = macro_f1
            best_epoch = epoch

        res = [epoch + 1, train_loss, test_loss, accuracy, macro_f1]
        row = [f"{epoch + 1:<10}"] + [f"{s:<10.4f}" for s in res[1:]]
        #print(" ".join(row))

    torch.save(best_model, "model.pt")

    return best_accuracy, best_macrof1, best_epoch
