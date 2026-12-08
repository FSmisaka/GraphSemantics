import torch
from torch import nn
from torch_geometric.utils import scatter


def mean_adjacency(edge_index, num_nodes, dtype=torch.float32):
    row, col = edge_index
    degree = torch.bincount(row, minlength=num_nodes)
    ptr = torch.cat((degree.new_zeros(1), degree.cumsum(0)))
    order = (row * num_nodes + col).argsort()
    values = degree[row[order]].to(dtype).reciprocal()
    return torch.sparse_csr_tensor(ptr, col[order], values, size=(num_nodes, num_nodes))


def neighbor_mean(x, edge_index):
    if edge_index.layout == torch.sparse_csr:
        return torch.sparse.mm(edge_index, x)
    row, col = edge_index
    return scatter(x[col], row, dim=0, dim_size=x.size(0), reduce="mean")


class MeanSAGELayer(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.self_linear = nn.Linear(in_dim, out_dim)
        self.neighbor_linear = nn.Linear(in_dim, out_dim, bias=False)

    def forward(self, x, edge_index, cached_mean=None):
        if cached_mean is not None:
            neighbors = self.neighbor_linear(cached_mean)
        elif self.neighbor_linear.out_features < self.neighbor_linear.in_features:
            neighbors = neighbor_mean(self.neighbor_linear(x), edge_index)
        else:
            neighbors = self.neighbor_linear(neighbor_mean(x, edge_index))
        return self.self_linear(x) + neighbors


class GraphSAGE(nn.Module):
    def __init__(self, in_dim, hidden_dim, num_classes, num_layers, dropout):
        super().__init__()
        dims = [in_dim] + [hidden_dim] * (num_layers - 1) + [num_classes]
        self.layers = nn.ModuleList(MeanSAGELayer(a, b) for a, b in zip(dims, dims[1:]))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index, first_mean=None):
        for i, layer in enumerate(self.layers):
            x = layer(x, edge_index, first_mean if i == 0 else None)
            if i < len(self.layers) - 1:
                x = self.dropout(x.relu())
        return x
