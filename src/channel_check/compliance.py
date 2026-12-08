from pathlib import Path
import numpy as np
import pandas as pd


def evaluate_compliance(metrics: dict, rules: list[dict]) -> list[dict]:
  """Evaluate scalar point metrics against pass/fail rules and compute margins."""
  results = []
  for rule in rules:
    metric_key = rule["metric"]
    if metric_key not in metrics:
      raise KeyError(f"Missing metric '{metric_key}' in extracted metrics.")

    val = float(metrics[metric_key])
    limit = float(rule["limit"])
    op = rule["op"]
    unit = rule.get("unit", "")

    if op == "<=":
      passed = val <= limit
      margin = limit - val
    elif op == ">=":
      passed = val >= limit
      margin = val - limit
    else:
      raise ValueError(f"Unsupported operator '{op}' in rule '{rule['name']}'.")

    results.append({
        "type": "point",
        "check": rule["name"],
        "band_or_freq": rule.get("freq_label", "-"),
        "measured": round(val, 3),
        "limit": f"{op} {limit} {unit}".strip(),
        "margin": round(margin, 3),
        "status": "PASS" if passed else "FAIL",
    })
  return results


def evaluate_band_masks(
    freqs_hz: np.ndarray,
    curves_db: dict[str, np.ndarray],
    mask_rules: list[dict],
) -> list[dict]:
  """Evaluate pass/fail masks across frequency bands using worst-case values."""
  freqs = np.asarray(freqs_hz, dtype=np.float64)
  results = []

  for rule in mask_rules:
    curve_key = rule["curve"]
    if curve_key not in curves_db:
      raise KeyError(f"Missing curve '{curve_key}' in mixed-mode curves.")

    values = np.asarray(curves_db[curve_key], dtype=np.float64)
    f_min_hz = float(rule["f_min_hz"])
    f_max_hz = float(rule["f_max_hz"])
    band_mask = (freqs >= f_min_hz) & (freqs <= f_max_hz)

    if not np.any(band_mask):
      raise ValueError(
          f"No frequency points in band [{f_min_hz}, {f_max_hz}] Hz for"
          f" '{rule['name']}'."
      )

    band_freqs = freqs[band_mask]
    band_vals = values[band_mask]
    op = rule["op"]
    limit = float(rule["limit"])
    unit = rule.get("unit", "")

    if op == "<=":
      idx = int(np.argmax(band_vals))
      worst_val = float(band_vals[idx])
      passed = worst_val <= limit
      margin = limit - worst_val
    elif op == ">=":
      idx = int(np.argmin(band_vals))
      worst_val = float(band_vals[idx])
      passed = worst_val >= limit
      margin = worst_val - limit
    else:
      raise ValueError(f"Unsupported operator '{op}' in rule '{rule['name']}'.")

    worst_ghz = round(float(band_freqs[idx] / 1e9), 3)
    f_min_ghz = round(f_min_hz / 1e9, 3)
    f_max_ghz = round(f_max_hz / 1e9, 3)

    results.append({
        "type": "band_mask",
        "check": rule["name"],
        "band_or_freq": f"{f_min_ghz}-{f_max_ghz} GHz (worst @ {worst_ghz} GHz)",
        "measured": round(worst_val, 3),
        "limit": f"{op} {limit} {unit}".strip(),
        "margin": round(margin, 3),
        "status": "PASS" if passed else "FAIL",
    })

  return results


from pathlib import Path
import pandas as pd


def write_report(
    part_name: str,
    evaluations: list[dict],
    out_dir: str | Path = "reports",
    *,
    source_file: str | Path | None = None,
    target_freq_hz: float | None = None,
    linear_floor: float | None = None,
    db_floor: float | None = None,
) -> Path:
  """Write combined CSV and Markdown compliance reports."""
  out_path = Path(out_dir)
  out_path.mkdir(parents=True, exist_ok=True)

  columns = [
      "type",
      "check",
      "band_or_freq",
      "measured",
      "limit",
      "margin",
      "status",
  ]
  df = pd.DataFrame(evaluations, columns=columns)
  csv_path = out_path / f"{part_name}_compliance.csv"
  md_path = out_path / f"{part_name}_compliance.md"

  df.to_csv(csv_path, index=False)

  if not evaluations:
    overall = "NO RULES EVALUATED"
  elif all(row.get("status") == "PASS" for row in evaluations):
    overall = "PASS"
  else:
    overall = "FAIL"

  table_md = (
      df.to_markdown(index=False) if not df.empty else "_No rules evaluated._"
  )

  md_lines = [
      f"# Compliance Report: {part_name}",
      "",
  ]
  if source_file is not None:
    md_lines.append(f"- **Source File:** `{source_file}`")
  if target_freq_hz is not None:
    md_lines.append(f"- **Target Frequency:** `{target_freq_hz / 1e9:.3f} GHz`")
  if linear_floor is not None or db_floor is not None:
    md_lines.append(
        f"- **Linear Floor / dB Floor:** `{linear_floor}` / `{db_floor} dB`"
    )
  md_lines.extend([
      "",
      f"**Overall Status:** {overall}",
      "",
      table_md,
      "",
      f"*CSV artifact:* `{csv_path.name}`",
  ])
  md_path.write_text("\n".join(md_lines), encoding="utf-8")
  return md_path