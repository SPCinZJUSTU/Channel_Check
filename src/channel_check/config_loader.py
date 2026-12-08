from pathlib import Path
from typing import Any
import yaml

DEFAULT_CONFIG: dict[str, Any] = {
    "globals": {
        "dB_floor": -240.0,
        "port_order": None,
        "target_freq_hz": 10e9,
        "report_dir": "reports",
    },
    "point_rules": [],
    "band_mask_rules": [],
}


def _deep_merge(
    base: dict[str, Any], override: dict[str, Any]
) -> dict[str, Any]:
  merged = dict(base)
  for key, value in override.items():
    if isinstance(value, dict) and isinstance(merged.get(key), dict):
      merged[key] = _deep_merge(merged[key], value)
    else:
      merged[key] = value
  return merged


def load_config(config_path: str | Path = "config.yml") -> dict[str, Any]:
  """Load config.yml and merge with DEFAULT_CONFIG so globals and rules exist."""
  path = Path(config_path)
  if not path.is_file():
    return _deep_merge(DEFAULT_CONFIG, {})

  with path.open("r", encoding="utf-8") as handle:
    loaded = yaml.safe_load(handle)

  if not isinstance(loaded, dict):
    return _deep_merge(DEFAULT_CONFIG, {})

  return _deep_merge(DEFAULT_CONFIG, loaded)