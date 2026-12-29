from pathlib import Path

import yaml

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


def load_config(name: str, config_dir: Path = CONFIG_DIR) -> dict:
    """Load configs/<name>.yaml."""
    return yaml.safe_load((Path(config_dir) / f"{name}.yaml").read_text())
