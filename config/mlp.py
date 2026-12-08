CONFIG = {
    "defaults": {"hidden_dim": 128, "num_layers": 2, "lr": 0.005,
                 "dropout": 0.3, "weight_decay": 0.0005},
    "search": {"hidden_dim": [128, 256], "num_layers": [1, 2, 3],
               "lr": [0.001, 0.005, 0.01], "dropout": [0.0, 0.3, 0.5],
               "weight_decay": [0.0, 0.0005]},
    "compact_axes": ("num_layers", "lr", "weight_decay"),
}
