from config.mlp import CONFIG as MLP_CONFIG

CONFIG = {**MLP_CONFIG, "compact_axes": ("num_layers", "lr", "weight_decay")}
