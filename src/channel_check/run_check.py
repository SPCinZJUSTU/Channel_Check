from datetime import datetime
from pathlib import Path
import sys

# Ensure `src/` is importable even without `pip install -e .`
PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
  sys.path.insert(0, str(SRC_DIR))

from channel_check.compliance import (
    evaluate_band_masks,
    evaluate_compliance,
    write_report,
)
from channel_check.config_loader import load_config
from channel_check.diff_metrics import (
    mag_to_db_safe,
    normalize_s_parameters,
    se_to_mixed_mode_4port,
)
from channel_check.touchstone_io import load_touchstone_se_data


def summarize_point_metrics(freqs_hz, mm_db: dict, target_freq_hz: float) -> dict:
  idx_target = int((abs(freqs_hz - target_freq_hz)).argmin())
  return {
      "sdd21_at_target_db": float(mm_db["sdd21_db"][idx_target]),
  }


def _clean_arg(val: str | None) -> str:
  """Strip surrounding quotes and whitespace from CLI/batch arguments."""
  if val is None:
    return ""
  return val.strip().strip('"').strip("'").strip()


def main(
    touchstone_path: str,
    part_name: str | None = None,
    config_path: str | Path = PROJECT_ROOT / "config.yml",
) -> None:
  cfg = load_config(config_path)
  g = cfg["globals"]

  cleaned_path = _clean_arg(touchstone_path)
  if not cleaned_path:
    raise ValueError("touchstone_path cannot be empty.")

  cleaned_part = _clean_arg(part_name)
  timestamp_name = f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
  resolved_name = cleaned_part if cleaned_part else timestamp_name

  freqs_hz, s_se = load_touchstone_se_data(cleaned_path)
  s_se_complex = normalize_s_parameters(s_se, fmt=str(g.get("s_format", "RI")))
  linear_floor = float(g.get("linear_floor", 1e-12))

  mm_db = se_to_mixed_mode_4port(
      s_se_complex,
      floor=linear_floor,
      port_order=g.get("port_order"),
  )

  point_metrics = summarize_point_metrics(
      freqs_hz,
      mm_db,
      float(g["target_freq_hz"]),
  )

  point_rules = []
  target_ghz = round(float(g["target_freq_hz"]) / 1e9, 3)
  for rule in cfg.get("point_rules", []):
    item = dict(rule)
    item.setdefault("freq_label", f"@ {target_ghz} GHz")
    point_rules.append(item)

  point_results = evaluate_compliance(point_metrics, point_rules)
  band_results = evaluate_band_masks(
      freqs_hz,
      mm_db,
      cfg.get("band_mask_rules", []),
  )

  all_results = point_results + band_results
  report_path = write_report(
      resolved_name,
      all_results,
      out_dir=g["report_dir"],
      source_file=cleaned_path,
      target_freq_hz=float(g["target_freq_hz"]),
      linear_floor=linear_floor,
      db_floor=g.get("dB_floor"),
  )
  print(f"Wrote combined compliance report: {report_path}")


if __name__ == "__main__":
  if len(sys.argv) < 2:
    raise SystemExit("Usage: run_check.py <touchstone_path> [part_name]")
  main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)