import numpy as np

def normalize_s_parameters(
    s_data: np.ndarray,
    fmt: str = "RI",
) -> np.ndarray:
  """Normalize S-parameters ('RI', 'MA', 'DB', or complex) to complex128 linear."""
  arr = np.asarray(s_data)

  # Already complex (e.g. from scikit-rf or pre-assembled complex S-matrix)
  if np.iscomplexobj(arr):
    return arr.astype(np.complex128, copy=False)

  mode = fmt.strip().upper()
  vals = arr.astype(np.float64, copy=False)

  if mode == "RI":
    if vals.shape[-1] == 2:
      return vals[..., 0] + 1j * vals[..., 1]
    return vals.astype(np.complex128)
  elif mode == "MA":
    if vals.shape[-1] != 2:
      raise ValueError("MA format requires last axis of size 2: [magnitude, angle_deg].")
    mag = np.maximum(vals[..., 0], 0.0)
    return mag * np.exp(1j * np.deg2rad(vals[..., 1]))
  elif mode == "DB":
    if vals.shape[-1] != 2:
      raise ValueError("DB format requires last axis of size 2: [db_mag, angle_deg].")
    mag = np.power(10.0, vals[..., 0] / 20.0)
    return mag * np.exp(1j * np.deg2rad(vals[..., 1]))
  else:
    raise ValueError(f"Unsupported S-parameter format: {fmt!r}")


def mag_to_db_safe(
    complex_curve: np.ndarray,
    floor: float = 1e-12,
    zero_db: float = -240.0,
) -> np.ndarray:
  """Convert complex linear values to dB at the output boundary."""
  if floor <= 0.0:
    raise ValueError(f"floor must be positive, got {floor}")

  mag = np.abs(np.asarray(complex_curve, dtype=np.complex128))
  has_signal = mag > float(floor)
  safe_mag = np.where(has_signal, mag, float(floor))
  db_vals = 20.0 * np.log10(safe_mag)
  return np.where(has_signal, db_vals, float(zero_db))

def touchstone_pair_to_complex(
    fmt: str,
    first: np.ndarray,
    second: np.ndarray,
) -> np.ndarray:
  """Convert Touchstone ('DB', 'MA', or 'RI') pairs to complex S-parameters."""
  mode = fmt.strip().upper()
  a = np.asarray(first, dtype=np.float64)
  b = np.asarray(second, dtype=np.float64)

  if mode == "DB":
    # In DB format, first is dB and second is angle in degrees
    mag = np.power(10.0, a / 20.0)
    return mag * np.exp(1j * np.deg2rad(b))
  elif mode == "MA":
    # In MA format, first is linear magnitude and second is angle in degrees
    return a * np.exp(1j * np.deg2rad(b))
  elif mode == "RI":
    # In RI format, first is real part and second is imaginary part
    return a + 1j * b
  else:
    raise ValueError(f"Unsupported Touchstone format: {fmt!r}")


def to_linear_magnitude(
    complex_curve: np.ndarray,
    zero_tol: float = 0.0,
) -> np.ndarray:
  """Return linear magnitude |S|, setting values <= zero_tol to exact 0.0."""
  mag = np.abs(np.asarray(complex_curve, dtype=np.complex128))
  if zero_tol > 0.0:
    return np.where(mag <= zero_tol, 0.0, mag)
  else:
    return mag


def to_db_safe(
    complex_curve: np.ndarray,
    floor: float = 1e-12,
    zero_db: float = -240.0,
) -> np.ndarray:
  """Convert complex curve to dB safely without log10(0) warnings."""
  if floor <= 0.0:
    raise ValueError("floor must be greater than 0")

  mag = np.abs(np.asarray(complex_curve, dtype=np.complex128))
  # Only compute log10 where magnitude exceeds floor; use zero_db otherwise
  has_signal = mag > float(floor)
  safe_mag = np.where(has_signal, mag, float(floor))
  db_values = 20.0 * np.log10(safe_mag)
  return np.where(has_signal, db_values, float(zero_db))
  
EXPECTED_DIFF_PORTS = ("P1+", "P1-", "P2+", "P2-")


def _normalize_port_label(label: str) -> str:
  return "".join(str(label).strip().upper().split())


def reorder_se_ports_to_canonical(
    s_se: np.ndarray,
    port_order: list[str] | tuple[str, ...] | None = None,
) -> np.ndarray:
  """Validate port_order and permute s_se axes to [P1+, P1-, P2+, P2-]."""
  s_arr = np.asarray(s_se, dtype=np.complex128)
  if s_arr.ndim != 3 or s_arr.shape[1:] != (4, 4):
    raise ValueError(
        f"Expected s_se with shape (N_freq, 4, 4), got {s_arr.shape}"
    )

  if port_order is None:
    return s_arr

  normalized = [_normalize_port_label(p) for p in port_order]
  if len(normalized) != 4:
    raise ValueError(
        f"port_order must contain exactly 4 ports, got {len(normalized)}:"
        f" {port_order}"
    )

  canonical_norm = [_normalize_port_label(p) for p in EXPECTED_DIFF_PORTS]
  if set(normalized) != set(canonical_norm):
    raise ValueError(
        f"Invalid port_order {port_order}; expected ports matching"
        f" {list(EXPECTED_DIFF_PORTS)}."
    )
  if len(set(normalized)) != 4:
    raise ValueError(
        f"Duplicate port labels found in port_order: {port_order}"
    )

  # perm[k] = index in `normalized` corresponding to canonical port k
  perm = [normalized.index(target) for target in canonical_norm]
  if perm == [0, 1, 2, 3]:
    return s_arr

  return s_arr[:, perm, :][:, :, perm]


def se_to_mixed_mode_4port(
    s_se: np.ndarray,
    floor: float = 1e-15,
    port_order: list[str] | tuple[str, ...] | None = None,
) -> dict[str, np.ndarray]:
  """Convert (N_freq, 4, 4) single-ended S-matrix to mixed-mode dB curves."""
  if floor <= 0:
    raise ValueError(f"floor must be positive, got {floor}")

  s_ordered = reorder_se_ports_to_canonical(s_se, port_order=port_order)

  m = (1.0 / np.sqrt(2.0)) * np.array(
      [
          [1.0, -1.0, 0.0, 0.0],
          [0.0, 0.0, 1.0, -1.0],
          [1.0, 1.0, 0.0, 0.0],
          [0.0, 0.0, 1.0, 1.0],
      ],
      dtype=np.complex128,
  )
  m_inv = np.linalg.inv(m)
  s_mm = np.einsum("ij,fjk,kl->fil", m, s_ordered, m_inv)

  def _to_db(complex_curve: np.ndarray) -> np.ndarray:
    return 20.0 * np.log10(np.maximum(np.abs(complex_curve), float(floor)))

  return {
      "sdd11_db": _to_db(s_mm[:, 0, 0]),
      "sdd21_db": _to_db(s_mm[:, 1, 0]),
      "scd21_db": _to_db(s_mm[:, 3, 0]),
      "scc11_db": _to_db(s_mm[:, 2, 2]),
  }