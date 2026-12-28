"""The models in this project, and where the files of each one live."""
from pathlib import Path

HERE = Path(__file__).parent

MODELS = {
    "gemma": {
        "repo": "mlx-community/gemma-3-4b-it-4bit", "sha": "93724907d4ed1745d2fe50baadf3b0b01a65abf2",
        "path": HERE / "models/gemma-3-4b-it-4bit",
        "probe": HERE / "runs/gemma-3-4b/probe.npz", "pilot": HERE / "runs/gemma-3-4b-arc",
        "main": HERE / "runs/main", "early": HERE / "runs/main_early",
        "layer": 18,
    },
    "qwen": {
        "repo": "mlx-community/Qwen3.5-4B-MLX-4bit", "sha": "32f3e8ecf65426fc3306969496342d504bfa13f3",
        "path": HERE / "models/Qwen3.5-4B-MLX-4bit",
        "probe": HERE / "runs/qwen-3.5-4b/probe.npz", "pilot": HERE / "runs/qwen-3.5-4b-arc",
        "main": HERE / "runs/qwen-main", "early": HERE / "runs/qwen-main_early",
        "layer": 20,  # picked on the English training pairs, written down before the main test
    },
}
