import hashlib
import json
import platform
from importlib.metadata import PackageNotFoundError, version
from tempfile import NamedTemporaryFile

import torch

from config.common import RESULTS


def signature(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    from pathlib import Path
    Path(stream.name).replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def environment(device):
    versions = {}
    for package in ("torch", "torch-geometric", "numpy", "scipy", "pandas",
                    "scikit-learn", "matplotlib", "transformers", "accelerate", "huggingface-hub"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            continue
    return {
        "python": platform.python_version(), "platform": platform.platform(),
        "device": str(device), "torch_threads": torch.get_num_threads(),
        "cuda": torch.version.cuda, "packages": versions,
    }


def results_root(args):
    return RESULTS / args.profile if args.profile else RESULTS


def profile_argument(parser):
    parser.add_argument("--profile", help="Use a separate results and checkpoint namespace")
