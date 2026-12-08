from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
CHECKPOINTS = ROOT / "checkpoint"
QWEN = ROOT / "Qwen3"
DATASETS = ("wikics", "roman_empire", "history")
SPLITS = ("train", "val", "test")
DATA_PROTOCOL = {
    "wikics": (11701, 431726, 300, 10, "official-0"),
    "roman_empire": (22662, 65854, 300, 18, "official-0"),
    "history": (41551, 503180, 768, 12, "randomstate-42-60-20-20"),
}
CONFIG = {
    "device": "cuda",
    "tuning_seed": 42,
    "seeds": (42, 43, 44),
    "split_seed": 42,
    "epochs": 300,
    "patience": 50,
    "cpu_threads": 4,
    "optimizer": "Adam",
    "selection": "maximum validation Accuracy, first tie",
    "smoke": {"epochs": 2, "patience": 2},
}
