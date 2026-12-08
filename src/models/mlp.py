from torch import nn


class MLP(nn.Module):
    def __init__(self, in_dim, hidden_dim, num_classes, num_layers, dropout):
        super().__init__()
        dims = [in_dim] + [hidden_dim] * (num_layers - 1) + [num_classes]
        layers = []
        for i, (d_in, d_out) in enumerate(zip(dims, dims[1:])):
            layers.append(nn.Linear(d_in, d_out))
            if i < num_layers - 1:
                layers.extend((nn.ReLU(), nn.Dropout(dropout)))
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)
