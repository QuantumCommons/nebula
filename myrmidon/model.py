from torch import nn


class MyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.ReLU(),
            nn.Conv2d(1, 1, 1, padding=1),
            nn.ReLU(),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(1, 1, 1, padding=1),
            nn.ReLU(),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(8 * 8, 8 * 8),
            nn.Linear(8 * 8, 8 * 8),
            nn.Linear(8 * 8, 8 * 8),
            nn.Linear(8 * 8, 8 * 8),
            nn.Linear(8 * 8, 8 * 8),
            nn.Linear(8 * 8, 10),
        )

    def forward(self, x):
        return self.net(x)
