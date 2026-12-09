from pathlib import Path
import numpy as np
import skrf as rf
from ansys.aedt.core import Circuit, Desktop

def load_touchstone_se_data(
    filepath: str | Path,
) -> tuple[np.ndarray, np.ndarray]:
  path = Path(filepath).resolve()
  if not path.exists():
    raise FileNotFoundError(f"Touchstone file not found: {path}")

  ts = rf.Network(input_file=str(path))

  # Convert frequency list/array to Hz
  freqs_hz = np.asarray(ts.f, dtype=np.float64)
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
      s_ij = np.asarray(ts.s[:, i, j], dtype=np.complex128)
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