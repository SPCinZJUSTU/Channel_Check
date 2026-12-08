from pathlib import Path
import numpy as np
import skrf as rf


def load_touchstone_se_data(
    filepath: str | Path,
) -> tuple[np.ndarray, np.ndarray]:
  """Load frequencies (Hz) and (N_freq, N_port, N_port) S-parameters."""
  ntwk = rf.Network(str(filepath))
  freqs_hz = np.asarray(ntwk.f, dtype=np.float64)
  s_se = np.asarray(ntwk.s, dtype=np.complex128)
  return freqs_hz, s_se
  """Load a Touchstone (.sNp) file via PyAEDT and return (freqs_hz, s_se).

  Returns:
      freqs_hz: 1D float64 array of frequencies in Hz, shape (N_freq,).
      s_se: 3D complex128 array of single-ended S-parameters, shape
        (N_freq, n_ports, n_ports).
  """
  path = Path(touchstone_path).resolve()
  if not path.exists():
    raise FileNotFoundError(f"Touchstone file not found: {path}")

  ts = TouchstoneData(input_file=str(path))

  # Convert frequency list/array to Hz
  freqs_hz = np.asarray(ts.frequencies, dtype=np.float64)
  unit_scale = {
      "hz": 1.0,
      "khz": 1e3,
      "mhz": 1e6,
      "ghz": 1e9,
  }.get(str(getattr(ts, "frequency_unit", "Hz")).strip().lower(), 1.0)
  freqs_hz = freqs_hz * unit_scale

  # Build complex (N_freq, n_ports, n_ports) single-ended S-parameter matrix
  n_ports = int(ts.n_ports)
  n_freq = len(freqs_hz)
  s_se = np.zeros((n_freq, n_ports, n_ports), dtype=np.complex128)

  for i in range(1, n_ports + 1):
    for j in range(1, n_ports + 1):
      s_ij = np.asarray(ts.get_s_parameter_data(i, j), dtype=np.complex128)
      s_se[:, i - 1, j - 1] = s_ij

  return freqs_hz, s_se


def import_touchstone_to_circuit(
    touchstone_path: str | Path,
    non_graphical: bool = True,
) -> None:
  """Optional helper: place the Touchstone N-port component in a Circuit design."""
  path = str(Path(touchstone_path).resolve())
  with Desktop(non_graphical=non_graphical, new_desktop=True):
    circuit = Circuit()
    circuit.modeler.components.create_touchstone_component(
        input_file=path,
        location=[0.0, 0.0],
    )