import matplotlib.pyplot as plt
import numpy as np
import torch


def compute_metrics(labels, probs):
    preds = probs.argmax(axis=1)
    n_classes = probs.shape[1]

    confusion = np.zeros((n_classes, n_classes), dtype=int)
    np.add.at(confusion, (labels, preds), 1)

    return {
        "confusion": confusion,
        "accuracy": np.mean(preds == labels),
    }


def show_dashboard(model, test_loader, train_losses, train_accs, val_losses, val_accs):
    model.eval()
    device = next(model.parameters()).device

    images_list, labels_list, probs_list = [], [], []
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            probs_list.append(torch.softmax(model(images), dim=1).cpu())
            images_list.append(images.cpu())
            labels_list.append(labels.cpu())

    images = torch.cat(images_list)
    labels = torch.cat(labels_list).numpy()
    probs = torch.cat(probs_list).numpy()
    preds = probs.argmax(axis=1)

    metrics = compute_metrics(labels, probs)
    confusion = metrics["confusion"]

    print(f"Test accuracy {metrics['accuracy']:.4f}")

    fig = plt.figure(figsize=(16, 10))
    grid = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.25)
    steps = range(1, len(train_losses) + 1)

    ax = fig.add_subplot(grid[0, 0])
    ax.plot(steps, train_losses, label="train")
    ax.plot(steps, val_losses, label="validation")
    ax.set_xlabel("step")
    ax.set_ylabel("loss")
    ax.legend()

    ax = fig.add_subplot(grid[0, 1])
    ax.plot(steps, train_accs, label="train")
    ax.plot(steps, val_accs, label="validation")
    ax.set_xlabel("step")
    ax.set_ylabel("accuracy")
    ax.legend()

    ax = fig.add_subplot(grid[1, 0])
    heatmap = ax.imshow(confusion, cmap="Blues")
    for actual in range(10):
        for predicted in range(10):
            value = confusion[actual, predicted]
            ax.text(
                predicted,
                actual,
                value,
                ha="center",
                va="center",
                color="white" if value > confusion.max() / 2 else "black",
            )
    ax.set_xlabel("predicted")
    ax.set_ylabel("actual")
    fig.colorbar(heatmap, ax=ax, fraction=0.046, pad=0.04)

    sample_grid = grid[1, 1].subgridspec(1, 3, wspace=0.3)
    for i in range(3):
        ax = fig.add_subplot(sample_grid[0, i])
        rand_idx = torch.randint(len(images), (1,)).item()
        image = images[rand_idx].squeeze() * 0.3081 + 0.1307
        ax.imshow(image, cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"pred: {preds[rand_idx]} | actual: {labels[rand_idx]}")
        ax.axis("off")

    fig.savefig("dashboard.png", dpi=120, bbox_inches="tight")
    plt.show()
