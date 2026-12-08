from channel_check.compliance import (
    evaluate_band_masks,
    evaluate_compliance,
    write_report,
)
import numpy as np
import pytest


def test_evaluate_compliance_point_rules_pass_and_fail():
  metrics = {"sdd21_at_target_db": -2.4, "max_sdd11_db": -8.5}
  rules = [
      {
          "name": "Insertion Loss",
          "metric": "sdd21_at_target_db",
          "op": ">=",
          "limit": -3.0,
          "unit": "dB",
      },
      {
          "name": "Return Loss",
          "metric": "max_sdd11_db",
          "op": "<=",
          "limit": -10.0,
          "unit": "dB",
      },
  ]

  results = evaluate_compliance(metrics, rules)
  assert len(results) == 2

  assert results[0]["status"] == "PASS"
  assert results[0]["margin"] == pytest.approx(0.6)

  assert results[1]["status"] == "FAIL"
  assert results[1]["margin"] == pytest.approx(-1.5)


def test_evaluate_compliance_missing_metric_raises():
  with pytest.raises(KeyError):
    evaluate_compliance(
        {}, [{"name": "Missing", "metric": "nope", "op": "<=", "limit": -10.0}]
    )


def test_evaluate_band_masks_finds_worst_case_per_band():
  freqs_hz = np.array([5e9, 9e9, 12e9, 18e9])
  # Sdd11: -14 dB in 0-10 GHz (worst -14 @ 9 GHz), -7.5 dB in 10-20 GHz (worst -7.5 @ 18 GHz)
  curves_db = {
      "sdd11_db": np.array([-18.0, -14.0, -11.0, -7.5]),
  }
  mask_rules = [
      {
          "name": "Sdd11 0-10 GHz",
          "curve": "sdd11_db",
          "f_min_hz": 0.0,
          "f_max_hz": 10e9,
          "op": "<=",
          "limit": -12.0,
          "unit": "dB",
      },
      {
          "name": "Sdd11 10-20 GHz",
          "curve": "sdd11_db",
          "f_min_hz": 10e9,
          "f_max_hz": 20e9,
          "op": "<=",
          "limit": -8.0,
          "unit": "dB",
      },
  ]

  res = evaluate_band_masks(freqs_hz, curves_db, mask_rules)
  assert res[0]["status"] == "PASS"
  assert res[0]["measured"] == -14.0
  assert "9.0 GHz" in res[0]["band_or_freq"]

  assert res[1]["status"] == "FAIL"
  assert res[1]["measured"] == -7.5
  assert res[1]["margin"] == pytest.approx(-0.5)
  assert "18.0 GHz" in res[1]["band_or_freq"]


def test_evaluate_band_masks_empty_band_raises():
  freqs_hz = np.array([1e9, 2e9])
  curves_db = {"sdd11_db": np.array([-15.0, -15.0])}
  rules = [{
      "name": "Out of range",
      "curve": "sdd11_db",
      "f_min_hz": 10e9,
      "f_max_hz": 20e9,
      "op": "<=",
      "limit": -10.0,
  }]

  with pytest.raises(ValueError, match="No frequency points"):
    evaluate_band_masks(freqs_hz, curves_db, rules)


def test_write_report_creates_csv_and_md(tmp_path):
  evaluations = [{
      "type": "point",
      "check": "Insertion Loss",
      "band_or_freq": "@ 10.0 GHz",
      "measured": -2.5,
      "limit": ">= -3.0 dB",
      "margin": 0.5,
      "status": "PASS",
  }]

  md_path = write_report("test_board", evaluations, out_dir=tmp_path)
  csv_path = tmp_path / "test_board_compliance.csv"

  assert md_path.exists()
  assert csv_path.exists()
  assert "**Overall Status:** PASS" in md_path.read_text(encoding="utf-8")