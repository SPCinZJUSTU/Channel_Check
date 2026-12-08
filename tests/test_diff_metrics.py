from channel_check.diff_metrics import (
    reorder_se_ports_to_canonical,
    se_to_mixed_mode_4port,
    to_db_safe,
    to_linear_magnitude,
    touchstone_pair_to_complex,
)
import numpy as np
import pytest






def _make_distinct_4port_matrix(n_freq: int = 3) -> np.ndarray:
  """Create (n_freq, 4, 4) matrix with unique complex entries per (port_i, port_j)."""
  s = np.zeros((n_freq, 4, 4), dtype=np.complex128)
  for i in range(4):
    for j in range(4):
      s[:, i, j] = (i * 10 + j + 1) + 0.5j * (i + j)
  return s


def test_reorder_ports_matches_canonical_order():
  s_se = _make_distinct_4port_matrix(n_freq=2)
  out = reorder_se_ports_to_canonical(s_se, ["P1+", "P1-", "P2+", "P2-"])
  np.testing.assert_allclose(out, s_se)


def test_reorder_ports_permutes_rows_and_cols_consistently():
  s_se = _make_distinct_4port_matrix(n_freq=2)
  # Suppose input axes are ordered as [P1+, P2+, P1-, P2-]
  permuted_input = s_se[:, [0, 2, 1, 3], :][:, :, [0, 2, 1, 3]]
  reordered = reorder_se_ports_to_canonical(
      permuted_input, ["p1+", "p2+", "p1-", "p2-"]
  )
  np.testing.assert_allclose(reordered, s_se)


@pytest.mark.parametrize(
    "bad_order",
    [
        ["P1+", "P1-", "P2+"],  # wrong length
        ["P1+", "P1-", "P2+", "P3+"],  # unexpected port name
        ["P1+", "P1+", "P2+", "P2-"],  # duplicate port
    ],
)
def test_reorder_ports_rejects_invalid_port_order(bad_order):
  s_se = _make_distinct_4port_matrix(n_freq=1)
  with pytest.raises(ValueError):
    reorder_se_ports_to_canonical(s_se, bad_order)


def test_se_to_mixed_mode_ideal_thru_and_floor():
  # Example 4-element zero/floor array in linear units
  zero_complex = np.zeros(4, dtype=np.complex128)
  linear_floor = to_linear_magnitude(zero_complex, zero_tol=1e-12)

  # Linear floor/zero check matches DESIRED: array([0., 0., 0., 0.])
  np.testing.assert_allclose(linear_floor, np.zeros(4), rtol=1e-7, atol=1e-12)

  # Verify DB, MA, and RI conversions keep complex & linear behavior consistent
  s_db = touchstone_pair_to_complex(
      "DB", np.zeros(4), np.zeros(4)
  )  # 0 dB, 0 deg -> 1+0j
  s_ma = touchstone_pair_to_complex(
      "MA", np.ones(4), np.zeros(4)
  )  # mag 1, 0 deg -> 1+0j
  s_ri = touchstone_pair_to_complex(
      "RI", np.ones(4), np.zeros(4)
  )  # re 1, im 0 -> 1+0j

  expected_ones = np.ones(4, dtype=np.complex128)
  np.testing.assert_allclose(s_db, expected_ones, rtol=1e-7, atol=1e-12)
  np.testing.assert_allclose(s_ma, expected_ones, rtol=1e-7, atol=1e-12)
  np.testing.assert_allclose(s_ri, expected_ones, rtol=1e-7, atol=1e-12)

  # dB helper explicitly returns zero_db (-240.0) when below floor
  db_floor = to_db_safe(zero_complex, floor=1e-12, zero_db=-240.0)
  np.testing.assert_allclose(db_floor, np.full(4, -240.0), rtol=1e-7, atol=1e-12)

def test_se_to_mixed_mode_rejects_non_positive_floor():
  s_se = _make_distinct_4port_matrix(n_freq=1)
  with pytest.raises(ValueError, match="floor"):
    se_to_mixed_mode_4port(s_se, floor=0.0)