import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from .model import MyModel
from .report import show_dashboard

BATCH_SIZE = 512
SUBSET_FRACTION = 0.1
TRAIN_VALIDATION_SPLIT = 0.5
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_data():

    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ]
    )

    train_dataset = datasets.MNIST(
        root="data",
        train=True,
        download=True,
        transform=transform,
    )
    test_dataset = datasets.MNIST(
        root="data",
        train=False,
        download=True,
        transform=transform,
    )

    n_train = int(len(train_dataset) * SUBSET_FRACTION)
    n_test = int(len(test_dataset) * SUBSET_FRACTION)

    train_indices = list(range(n_train))
    test_indices = list(range(n_test))

    n_val = int(n_train * TRAIN_VALIDATION_SPLIT)
    val_indices = train_indices[:n_val]
    train_indices = train_indices[n_val:]

    train_loader = DataLoader(
        Subset(train_dataset, train_indices),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )
    val_loader = DataLoader(
        Subset(train_dataset, val_indices),
        batch_size=BATCH_SIZE,
    )
    test_loader = DataLoader(
        Subset(test_dataset, test_indices),
        batch_size=BATCH_SIZE,
    )

    return train_loader, val_loader, test_loader


def evaluate(model, loader, criterion):
    model.eval()
    total_loss = 0.0
    correct = 0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            logits = model(images)

            total_loss += criterion(logits, labels).item() * labels.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()

    return total_loss / len(loader.dataset), correct / len(loader.dataset)


def train(train_loader, val_loader):
    model = MyModel().to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=1)

    train_losses, train_accs = [], []
    val_losses, val_accs = [], []

    for e in range(0, 3):
        for images, labels in train_loader:
            model.train()
            images, labels = images.to(DEVICE), labels.to(DEVICE)

            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            train_losses.append(loss.item())
            train_accs.append((logits.argmax(dim=1) == labels).float().mean().item())

            val_loss, val_acc = evaluate(model, val_loader, criterion)
            val_losses.append(val_loss)
            val_accs.append(val_acc)

        print(
            f"{e + 1} | "
            f"train loss {train_losses[-1]:.4f} | "
            f"val loss {val_losses[-1]:.4f} | "
            f"val acc {val_accs[-1]:.4f}"
        )

    return model, train_losses, train_accs, val_losses, val_accs


def main():
    print("Device:", DEVICE)

    train_loader, val_loader, test_loader = get_data()
    print(
        f"Train: {len(train_loader.dataset)} | "
        f"Val: {len(val_loader.dataset)} | "
        f"Test: {len(test_loader.dataset)}"
    )

    model, train_losses, train_accs, val_losses, val_accs = train(
        train_loader, val_loader
    )

    show_dashboard(model, test_loader, train_losses, train_accs, val_losses, val_accs)


if __name__ == "__main__":
    main()
