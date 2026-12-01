from torch import nn

INPUT_SIZE = 3 * 32 * 32
NUM_CLASSES = 10


class CifarMLP(nn.Module):
    """Fully connected classifier for 32x32 RGB images (no convolutions).

    Each hidden layer is Linear -> BatchNorm1d -> ReLU -> Dropout. The output
    layer returns raw logits; CrossEntropyLoss applies the softmax.
    """

    def __init__(self, hidden=(1024, 512, 256), dropout=0.3):
        super().__init__()
        self.hidden = tuple(hidden)
        self.dropout = dropout
        layers = [nn.Flatten()]
        n_in = INPUT_SIZE
        for n_out in self.hidden:
            layers += [
                nn.Linear(n_in, n_out),
                nn.BatchNorm1d(n_out),
                nn.ReLU(),
                nn.Dropout(dropout),
            ]
            n_in = n_out
        layers.append(nn.Linear(n_in, NUM_CLASSES))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

    @property
    def config(self):
        # saved in the checkpoint so the app can rebuild the same architecture
        return {"hidden": list(self.hidden), "dropout": self.dropout}
