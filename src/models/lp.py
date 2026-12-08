import torch
from torch import nn

from src.models.graphsage import mean_adjacency, neighbor_mean


class LabelPropagation(nn.Module):
    def __init__(self, alpha, num_iters):
        super().__init__()
        self.alpha = alpha
        self.num_iters = num_iters

    def iterate(self, edge_index, y, train_mask, num_classes):
        edge_index = edge_index[:, edge_index[0] != edge_index[1]]
        graph = (edge_index if edge_index.device.type == "mps"
                 else mean_adjacency(edge_index, len(y)))
        labels = torch.zeros((len(y), num_classes), device=y.device)
        labels[train_mask, y[train_mask]] = 1
        prob = labels
        restart = (1 - self.alpha) * labels
        for iteration in range(1, self.num_iters + 1):
            prob = self.alpha * neighbor_mean(prob, graph) + restart
            yield iteration, prob

    def forward(self, edge_index, y, train_mask, num_classes):
        for _, prob in self.iterate(edge_index, y, train_mask, num_classes):
            pass
        return prob

    @staticmethod
    def labels(scores, y_train, num_classes):
        fallback = scores.amax(dim=1) == 0
        majority = torch.bincount(y_train.cpu(), minlength=num_classes).argmax().item()
        return scores.argmax(dim=1).masked_fill(fallback, majority), fallback
