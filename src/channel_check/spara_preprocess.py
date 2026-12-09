from typing import Literal, Optional, Sequence
import numpy as np
import skrf as rf

DCExtrapolationMode = Literal["linear", "cubic"]
InterpCoords = Literal["cart", "polar"]


def build_uniform_frequency(
    freqs_hz: Sequence[float] | np.ndarray,
    start_hz: Optional[float] = None,
    stop_hz: Optional[float] = None,
    n_points: Optional[int] = None,
    step_hz: Optional[float] = None,
    include_dc: bool = False,
) -> rf.Frequency:
    """Create a uniformly spaced scikit-rf Frequency grid in Hz."""
    f_arr = np.asarray(freqs_hz, dtype=float)
    if f_arr.ndim != 1 or f_arr.size < 2:
        raise ValueError("freqs_hz must be a 1D array with at least 2 frequency points.")
    if not np.all(np.diff(f_arr) > 0):
        raise ValueError("freqs_hz must be strictly increasing.")

    f_start = 0.0 if include_dc else (float(start_hz) if start_hz is not None else float(f_arr[0]))
    f_stop = float(stop_hz) if stop_hz is not None else float(f_arr[-1])
    if f_stop <= f_start:
        raise ValueError("stop_hz must be greater than start_hz (or 0.0 when include_dc=True).")

    if n_points is not None and step_hz is not None:
        raise ValueError("Specify either n_points or step_hz, not both.")

    if step_hz is not None:
        if step_hz <= 0:
            raise ValueError("step_hz must be positive.")
        grid_hz = np.arange(f_start, f_stop + 0.5 * step_hz, step_hz, dtype=float)
        grid_hz = grid_hz[grid_hz <= f_stop + 1e-9]
    else:
        pts = int(n_points) if n_points is not None else int(f_arr.size)
        if pts < 2:
            raise ValueError("n_points must be at least 2.")
        grid_hz = np.linspace(f_start, f_stop, pts, dtype=float)

    return rf.Frequency.from_f(grid_hz, unit="Hz")


def preprocess_sparameters(
    s_params: np.ndarray,
    freqs_hz: Optional[Sequence[float] | np.ndarray] = None,
    *,
    z0: complex | Sequence[complex] | np.ndarray = 50.0,
    target_freqs_hz: Optional[Sequence[float] | np.ndarray] = None,
    uniform_step_hz: Optional[float] = None,
    uniform_n_points: Optional[int] = None,
    interp_kind: str = "cubic",
    interp_coords: InterpCoords = "cart",
    extrapolate_dc: bool = False,
    dc_mode: DCExtrapolationMode = "linear",
    dc_sparam: Optional[np.ndarray] = None,
    dc_points: Optional[int] = None,
) -> tuple[np.ndarray, np.ndarray, rf.Network]:
    """
    Preprocess a complex S-parameter matrix (shape: [n_freq, n_ports, n_ports]).

    Workflow:
      1. Wrap S-parameters and frequency axis (defaulting to a normalized 0..1 Hz axis if omitted)
         into an `skrf.Network`.
      2. Optionally extrapolate down to DC (0 Hz) using `Network.extrapolate_to_dc`
         with linear or cubic interpolation/extrapolation.
      3. Interpolate/resample onto a target or uniform frequency grid using `Network.interpolate`.

    Returns:
      s_out: preprocessed complex S-parameter array of shape [n_out_freq, n_ports, n_ports]
      f_out_hz: 1D frequency array in Hz corresponding to s_out
      ntwk_out: resulting `skrf.Network`
    """
    s_arr = np.asarray(s_params, dtype=np.complex128)
    if s_arr.ndim != 3 or s_arr.shape[1] != s_arr.shape[2]:
        raise ValueError("s_params must have shape (n_freq, n_ports, n_ports).")

    n_freq = s_arr.shape[0]
    if freqs_hz is None:
        f_in_hz = np.linspace(0.0, 1.0, n_freq, dtype=float)
    else:
        f_in_hz = np.asarray(freqs_hz, dtype=float)
        if f_in_hz.shape != (n_freq,):
            raise ValueError(f"freqs_hz must have shape ({n_freq},), got {f_in_hz.shape}.")

    freq_obj = rf.Frequency.from_f(f_in_hz, unit="Hz")
    ntwk = rf.Network(frequency=freq_obj, s=s_arr, z0=z0)

    if extrapolate_dc:
        if dc_mode not in ("linear", "cubic"):
            raise ValueError("dc_mode must be 'linear' or 'cubic'.")
        if dc_mode == "cubic" and ntwk.frequency.npoints < 4 and dc_sparam is None:
            raise ValueError("Cubic DC extrapolation without explicit dc_sparam requires >= 4 points.")

        ntwk = ntwk.extrapolate_to_dc(
            points=dc_points,
            dc_sparam=dc_sparam,
            kind=dc_mode,
            coords=interp_coords,
        )

    if target_freqs_hz is not None:
        grid_freq = rf.Frequency.from_f(np.asarray(target_freqs_hz, dtype=float), unit="Hz")
        ntwk = ntwk.interpolate(grid_freq, basis="s", coords=interp_coords, kind=interp_kind)
    elif uniform_step_hz is not None or uniform_n_points is not None:
        grid_freq = build_uniform_frequency(
            freqs_hz=ntwk.frequency.f,
            step_hz=uniform_step_hz,
            n_points=uniform_n_points,
            include_dc=False,
        )
        ntwk = ntwk.interpolate(grid_freq, basis="s", coords=interp_coords, kind=interp_kind)

    return ntwk.s.copy(), ntwk.frequency.f.copy(), ntwk


if __name__ == "__main__":
    # Example: 2-port complex S-parameters over non-uniform frequencies (1 GHz to 10 GHz)
    rng = np.random.default_rng(42)
    freqs_ghz = np.array([1.0, 1.3, 2.1, 3.4, 5.0, 6.8, 8.2, 10.0])
    freqs_hz = freqs_ghz * 1e9

    # Synthetic 2-port passive-like response
    phase = np.exp(-1j * 2 * np.pi * freqs_ghz * 0.05)
    s_demo = np.zeros((freqs_hz.size, 2, 2), dtype=np.complex128)
    s_demo[:, 0, 0] = 0.05 * np.exp(-1j * 0.3 * freqs_ghz) + 0.01 * rng.standard_normal(freqs_hz.size)
    s_demo[:, 1, 1] = 0.04 * np.exp(-1j * 0.25 * freqs_ghz)
    s_demo[:, 1, 0] = 0.92 * phase
    s_demo[:, 0, 1] = 0.92 * phase

    # 1) Complex interpolation onto a uniform grid (e.g., 0.5 GHz step from 1 GHz to 10 GHz)
    s_uni, f_uni_hz, _ = preprocess_sparameters(
        s_params=s_demo,
        freqs_hz=freqs_hz,
        z0=50.0,
        uniform_step_hz=0.5e9,
        interp_kind="cubic",
        interp_coords="cart",
    )

    # 2) DC extrapolation ("linear" or "cubic") + uniform grid
    s_dc_lin, f_dc_lin_hz, _ = preprocess_sparameters(
        s_params=s_demo,
        freqs_hz=freqs_hz,
        z0=50.0,
        uniform_step_hz=0.5e9,
        interp_kind="linear",
        interp_coords="cart",
        extrapolate_dc=True,
        dc_mode="linear",
    )

    s_dc_cub, f_dc_cub_hz, _ = preprocess_sparameters(
        s_params=s_demo,
        freqs_hz=freqs_hz,
        z0=50.0,
        uniform_step_hz=0.5e9,
        interp_kind="cubic",
        interp_coords="polar",
        extrapolate_dc=True,
        dc_mode="cubic",
    )

    print("Uniform grid shape:", s_uni.shape, "f[0..2] (GHz):", f_uni_hz[:3] / 1e9)
    print("DC linear start freq (GHz):", f_dc_lin_hz[0] / 1e9, "shape:", s_dc_lin.shape)
    print("DC cubic start freq (GHz):", f_dc_cub_hz[0] / 1e9, "shape:", s_dc_cub.shape)