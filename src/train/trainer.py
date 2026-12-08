import random
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from src.eval.metrics import classification_metrics
from src.models.graphsage import GraphSAGE, mean_adjacency, neighbor_mean
from src.models.lp import LabelPropagation
from src.models.mlp import MLP


def seed_everything(seed):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False


def build_model(name, in_dim, num_classes, config):
    model = {"mlp": MLP, "graphsage": GraphSAGE}[name]
    return model(in_dim, config["hidden_dim"], num_classes, config["num_layers"], config["dropout"])


def inputs_for(name, x, edges, device):
    if name == "mlp":
        return (x.to(device),)
    adj = mean_adjacency(edges, len(x), x.dtype)
    first_mean = neighbor_mean(x, adj)
    graph = edges.to(device) if torch.device(device).type == "mps" else adj.to(device)
    return x.to(device), graph, first_mean.to(device)


def train_epoch(model, inputs, y, train_ids, optimizer):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    logits = model(*inputs)
    F.cross_entropy(logits[train_ids], y[train_ids]).backward()
    optimizer.step()


@torch.no_grad()
def validate(model, inputs, y, ids, num_classes):
    model.eval()
    logits = model(*inputs)
    log_prob = logits.log_softmax(dim=1)
    predicted = logits.argmax(dim=1).cpu().numpy()
    targets = y.cpu().numpy()
    log_prob = log_prob.cpu().numpy()
    return {
        split: {"loss": float(-log_prob[index, targets[index]].mean()),
                **classification_metrics(targets[index], predicted[index], num_classes)}
        for split, index in ids.items()
    }


def flatten_stats(index, key, stats):
    return {key: index, **{
        f"{split}_{metric}": values[metric]
        for split, values in stats.items()
        for metric in ("loss", "accuracy", "macro_f1", "fallback_rate") if metric in values
    }}


def fit(model, inputs, data, config):
    device = config["environment"]["device"]
    y = data.y.to(device)
    ids = {s: torch.where(data[f"{s}_mask"])[0] for s in ("train", "val")}
    loss_ids = ids["train"].to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["params"]["lr"],
                                 weight_decay=config["params"]["weight_decay"])
    best, state, history = None, None, []
    start = perf_counter()
    for epoch in range(1, config["epochs"] + 1):
        train_epoch(model, inputs, y, loss_ids, optimizer)
        scores = validate(model, inputs, y, ids, data.num_classes)
        history.append(flatten_stats(epoch, "epoch", scores))
        val = scores["val"]
        if best is None or val["accuracy"] > best["validation"]["accuracy"]:
            best = {"best_epoch": epoch, "validation": val}
            state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        if epoch - best["best_epoch"] >= config["patience"]:
            break
    return state, history, {**best, "epochs_completed": len(history),
                            "training_seconds": perf_counter() - start}


def propagation_history(data, alpha, iterations, device):
    y = data.y.to(device)
    train = data.train_mask.to(device)
    ids = {s: data[f"{s}_mask"].numpy() for s in ("train", "val")}
    targets = data.y.numpy()
    lp = LabelPropagation(alpha, iterations)
    history = []
    for step, scores in lp.iterate(data.edge_index.to(device), y, train, data.num_classes):
        pred, fallback = lp.labels(scores, y[train], data.num_classes)
        pred, fallback = pred.cpu().numpy(), fallback.cpu().numpy()
        stats = {
            split: {**classification_metrics(targets[index], pred[index], data.num_classes),
                    "fallback_rate": float(fallback[index].mean())}
            for split, index in ids.items()
        }
        history.append(flatten_stats(step, "iteration", stats))
    return history
