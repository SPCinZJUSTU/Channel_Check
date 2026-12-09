"""
channel_sim.py
Reusable channel-characterization module starting from preprocessed complex S-parameters,
with PRBS / NRZ / PAM4 stimulus generation and configurable TX pulse shaping.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np

ModulationType = Literal["NRZ", "PAM4"]
PatternType = Literal["PRBS", "CLOCK"]
PulseShapeType = Literal["rect", "raised_cosine", "rrc", "gaussian"]


@dataclass
class ChannelConfig:
    """Configuration for TX stimulus, pulse shaping, channel response, and PyAEDT hook."""

    symbol_rate_bps: float = 28e9
    modulation: ModulationType = "PAM4"
    pattern_type: PatternType = "PRBS"
    prbs_order: int = 7
    num_symbols: int = 512
    v_swing: float = 0.8
    samples_per_symbol: int = 32
    pulse_shape: PulseShapeType = "raised_cosine"
    roll_off: float = 0.35          # Alpha / roll-off for raised_cosine and rrc (0.0 to 1.0)
    pulse_span_ui: int = 6          # Filter length in unit intervals (UI)
    bt_product: float = 0.5         # Bandwidth-time product (BT) for Gaussian pulse shaping
    tx_port: int = 1
    rx_port: int = 2
    n_fft: int | None = None


def generate_prbs(order: int, length: int) -> np.ndarray:
    """Generate a PRBS bit array of length `length` using a linear-feedback shift register."""
    if length <= 0:
        return np.array([], dtype=int)
    lfsr = (1 << order) - 1
    taps_map = {
        7: (7, 6),
        9: (9, 5),
        11: (11, 9),
        15: (15, 14),
        23: (23, 18),
        31: (31, 28),
    }
    t1, t2 = taps_map.get(order, (order, max(1, order - 1)))
    bits = np.empty(length, dtype=int)
    for i in range(length):
        fb = ((lfsr >> (t1 - 1)) ^ (lfsr >> (t2 - 1))) & 1
        bits[i] = fb
        lfsr = (((lfsr << 1) & ((1 << order) - 1)) | fb) or ((1 << order) - 1)
    return bits


def build_symbol_stream(cfg: ChannelConfig) -> np.ndarray:
    """Map PRBS or CLOCK bits to NRZ (2-level) or Gray-coded PAM4 (4-level) symbols."""
    mod = cfg.modulation.upper()
    ptype = cfg.pattern_type.upper()
    bits_per_sym = 2 if mod == "PAM4" else 1
    total_bits = cfg.num_symbols * bits_per_sym

    raw_bits = (
        generate_prbs(cfg.prbs_order, total_bits)
        if ptype == "PRBS"
        else np.arange(total_bits) % 2
    )

    if mod == "NRZ":
        levels = np.array([-0.5 * cfg.v_swing, 0.5 * cfg.v_swing], dtype=float)
        return levels[raw_bits[: cfg.num_symbols]]

    if mod == "PAM4":
        gray_map = {
            (0, 0): -3.0,
            (0, 1): -1.0,
            (1, 1): 1.0,
            (1, 0): 3.0,
        }
        scale = (0.5 * cfg.v_swing) / 3.0
        return np.array(
            [
                gray_map[(int(raw_bits[2 * i]), int(raw_bits[2 * i + 1]))] * scale
                for i in range(cfg.num_symbols)
            ],
            dtype=float,
        )

    raise ValueError(f"Unsupported modulation: {cfg.modulation}")


def build_tx_pulse_filter(cfg: ChannelConfig) -> np.ndarray:
    """
    Build a unit-energy TX pulse-shaping kernel sampled at `cfg.samples_per_symbol` per UI.

    Supported `pulse_shape` values:
      - "rect"         : rectangular NRZ/PAM4 symbol pulse
      - "raised_cosine": Nyquist raised-cosine pulse with roll-off `cfg.roll_off`
      - "rrc"          : root-raised-cosine pulse with roll-off `cfg.roll_off`
      - "gaussian"     : Gaussian pulse with bandwidth-time product `cfg.bt_product`
    """
    sps = max(4, int(cfg.samples_per_symbol))
    span = max(2, int(cfg.pulse_span_ui))
    shape = cfg.pulse_shape.lower()

    if shape == "rect":
        h = np.ones(sps, dtype=float)
        return h / np.sqrt(np.sum(h**2))

    n_taps = span * sps + 1
    # Normalized time t / T_sym centered at 0
    t = (np.arange(n_taps, dtype=float) - (n_taps - 1) / 2.0) / float(sps)
    beta = float(np.clip(cfg.roll_off, 1e-6, 0.999))

    if shape == "raised_cosine":
        h = np.empty_like(t)
        for idx, ti in enumerate(t):
            denom = 1.0 - (2.0 * beta * ti) ** 2
            if abs(ti) < 1e-12:
                h[idx] = 1.0
            elif abs(denom) < 1e-12:
                h[idx] = (beta / 2.0) * math.sin(math.pi / (2.0 * beta))
            else:
                sinc_val = math.sin(math.pi * ti) / (math.pi * ti)
                cos_val = math.cos(math.pi * beta * ti)
                h[idx] = sinc_val * cos_val / denom
    elif shape == "rrc":
        h = np.empty_like(t)
        for idx, ti in enumerate(t):
            if abs(ti) < 1e-12:
                h[idx] = 1.0 - beta + 4.0 * beta / math.pi
            elif abs(abs(4.0 * beta * ti) - 1.0) < 1e-12:
                term1 = (1.0 + 2.0 / math.pi) * math.sin(math.pi / (4.0 * beta))
                term2 = (1.0 - 2.0 / math.pi) * math.cos(math.pi / (4.0 * beta))
                h[idx] = (beta / math.sqrt(2.0)) * (term1 + term2)
            else:
                num = (
                    math.sin(math.pi * ti * (1.0 - beta))
                    + 4.0 * beta * ti * math.cos(math.pi * ti * (1.0 + beta))
                )
                den = math.pi * ti * (1.0 - (4.0 * beta * ti) ** 2)
                h[idx] = num / den
    elif shape == "gaussian":
        bt = max(0.05, float(cfg.bt_product))
        sigma = math.sqrt(math.log(2.0)) / (2.0 * math.pi * bt)
        h = np.exp(-0.5 * (t / sigma) ** 2)
    else:
        raise ValueError(f"Unsupported pulse_shape: {cfg.pulse_shape}")

    norm = float(np.sqrt(np.sum(h**2)))
    return h / norm if norm > 0.0 else h


def shape_tx_waveform(symbols: np.ndarray, cfg: ChannelConfig) -> tuple[np.ndarray, np.ndarray]:
    """Upsample symbol stream and apply TX pulse shaping, returning (t_tx_s, tx_waveform_v)."""
    sps = max(4, int(cfg.samples_per_symbol))
    ui = 1.0 / cfg.symbol_rate_bps
    dt = ui / float(sps)

    # Impulse train at symbol centers, scaled so steady-state level matches symbol amplitude
    impulse_train = np.zeros(len(symbols) * sps, dtype=float)
    impulse_train[sps // 2 :: sps] = symbols * float(sps)

    pulse_filter = build_tx_pulse_filter(cfg)
    # Normalize filter area to 1.0 for level preservation
    area_filter = pulse_filter / max(float(np.sum(pulse_filter)), 1e-15)
    tx_wave = np.convolve(impulse_train, area_filter, mode="same")
    t_tx = np.arange(len(tx_wave), dtype=float) * dt
    return t_tx, tx_wave


def extract_transfer_function(
    freqs_hz: np.ndarray,
    s_matrix: np.ndarray,
    tx_port: int = 1,
    rx_port: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Extract frequency array and complex transfer response from a preprocessed S-matrix.

    Accepts:
      - `s_matrix` of shape `(N_freq, N_ports, N_ports)` (1-based `tx_port`, `rx_port`)
      - `s_matrix` of shape `(N_freq,)` already representing the transfer response
    """
    freqs = np.asarray(freqs_hz, dtype=float)
    s_arr = np.asarray(s_matrix, dtype=np.complex128)

    if freqs.ndim != 1 or len(freqs) < 2:
        raise ValueError("`freqs_hz` must be a 1D array with at least 2 frequency points.")

    order = np.argsort(freqs)
    freqs = freqs[order]

    if s_arr.ndim == 3:
        if s_arr.shape[0] != len(freqs):
            raise ValueError("`s_matrix` first dimension must match `freqs_hz`.")
        h_f = s_arr[order, rx_port - 1, tx_port - 1]
    elif s_arr.ndim == 1:
        if len(s_arr) != len(freqs):
            raise ValueError("1D `s_matrix` must match `freqs_hz` length.")
        h_f = s_arr[order]
    else:
        raise ValueError("`s_matrix` must have shape (N_freq, N_ports, N_ports) or (N_freq,).")

    return freqs, h_f


def compute_impulse_response(
    freqs_hz: np.ndarray,
    s_matrix: np.ndarray,
    tx_port: int = 1,
    rx_port: int = 2,
    n_fft: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute real-valued time-domain channel impulse response from complex S-parameters."""
    freqs, h_f = extract_transfer_function(freqs_hz, s_matrix, tx_port=tx_port, rx_port=rx_port)
    f_max = float(freqs[-1])
    if f_max <= 0.0:
        raise ValueError("Maximum frequency in `freqs_hz` must be positive.")

    fft_len = n_fft or max(1024, 1 << int(math.ceil(math.log2(len(freqs) * 4))))
    if fft_len % 2 != 0:
        fft_len += 1

    f_grid = np.linspace(0.0, f_max, fft_len // 2 + 1)
    h_interp = np.interp(f_grid, freqs, h_f.real) + 1j * np.interp(f_grid, freqs, h_f.imag)
    h_interp[0] = complex(h_interp[0].real, 0.0)
    h_interp[-1] = complex(h_interp[-1].real, 0.0)

    df = float(f_grid[1] - f_grid[0])
    dt = 1.0 / (fft_len * df)
    impulse = np.fft.irfft(h_interp, n=fft_len) * (fft_len * df)
    time_s = np.arange(fft_len, dtype=float) * dt
    return time_s, impulse


def simulate_channel_waveform(
    freqs_hz: np.ndarray,
    s_matrix: np.ndarray,
    cfg: ChannelConfig,
) -> dict[str, np.ndarray]:
    """Generate TX pulse-shaped waveform, convolve with S-parameter impulse response, and return arrays."""
    symbols = build_symbol_stream(cfg)
    t_wave, tx_wave = shape_tx_waveform(symbols, cfg)
    dt = float(t_wave[1] - t_wave[0]) if len(t_wave) > 1 else 1.0 / cfg.symbol_rate_bps
    ui = 1.0 / cfg.symbol_rate_bps

    t_imp, h_imp = compute_impulse_response(
        freqs_hz=freqs_hz,
        s_matrix=s_matrix,
        tx_port=cfg.tx_port,
        rx_port=cfg.rx_port,
        n_fft=cfg.n_fft,
    )
    dt_imp = float(np.median(np.diff(t_imp)))
    h_window_t = np.arange(0.0, min(float(t_imp[-1]), 25.0 * ui), dt, dtype=float)
    h_resamp = np.interp(h_window_t, t_imp, h_imp)
    rx_wave = np.convolve(tx_wave, h_resamp * (dt / max(dt_imp, 1e-15)), mode="full")[: len(t_wave)]

    return {
        "symbols": symbols,
        "t_imp": t_imp,
        "h_imp": h_imp,
        "t_wave": t_wave,
        "tx_wave": tx_wave,
        "rx_wave": rx_wave,
    }


def plot_impulse_and_eye(
    sim_data: dict[str, np.ndarray],
    symbol_rate_bps: float,
    num_ui_window: float = 2.0,
    skip_ui: int = 20,
    max_traces: int = 400,
    impulse_png: str | None = None,
    eye_png: str | None = None,
):
    """Plot (and optionally save) the channel impulse response and folded eye diagram."""
    t_imp = sim_data["t_imp"]
    h_imp = sim_data["h_imp"]
    t_wave = sim_data["t_wave"]
    rx_wave = sim_data["rx_wave"]

    fig_imp, ax_imp = plt.subplots(figsize=(7.5, 3.8))
    ax_imp.plot(t_imp * 1e9, h_imp, linewidth=1.2)
    ax_imp.set_title("Channel Impulse Response")
    ax_imp.set_xlabel("Time (ns)")
    ax_imp.set_ylabel("Amplitude")
    ax_imp.grid(True, alpha=0.3)
    fig_imp.tight_layout()
    if impulse_png:
        fig_imp.savefig(impulse_png, dpi=150)

    ui = 1.0 / symbol_rate_bps
    t_start = float(t_wave[0]) + skip_ui * ui
    mask = t_wave >= t_start
    t_sub = t_wave[mask] - t_start
    v_sub = rx_wave[mask]

    fig_eye, ax_eye = plt.subplots(figsize=(7.5, 4.2))
    if len(t_sub) > 10:
        dt = float(np.median(np.diff(t_sub)))
        samples_per_eye = max(20, int(round((num_ui_window * ui) / dt)))
        eye_time_ps = np.linspace(0.0, num_ui_window * ui * 1e12, samples_per_eye)
        t_max = float(t_sub[-1]) - num_ui_window * ui
        cur_t = 0.0
        traces = 0
        while cur_t < t_max and traces < max_traces:
            idx0 = int(np.searchsorted(t_sub, cur_t))
            idx1 = idx0 + samples_per_eye
            if idx1 <= len(v_sub):
                ax_eye.plot(eye_time_ps, v_sub[idx0:idx1], alpha=0.25, linewidth=0.8, color="C0")
                traces += 1
            cur_t += ui

    ax_eye.set_title(f"Eye Diagram ({symbol_rate_bps / 1e9:.2f} GSym/s, {num_ui_window:.1f} UI)")
    ax_eye.set_xlabel("Time (ps)")
    ax_eye.set_ylabel("Voltage (V)")
    ax_eye.grid(True, alpha=0.3)
    fig_eye.tight_layout()
    if eye_png:
        fig_eye.savefig(eye_png, dpi=150)

    return fig_imp, fig_eye


def run_pyaedt_transient(
    snp_path: str,
    cfg: ChannelConfig,
    aedt_version: str = "2025.2",
    non_graphical: bool = True,
):
    """Optional PyAEDT Circuit/Nexxim transient hook when a Touchstone file path is also used."""
    from ansys.aedt.core import Circuit, Desktop

    symbols = build_symbol_stream(cfg)
    ui = 1.0 / cfg.symbol_rate_bps
    t_stop = len(symbols) * ui
    t_step = min(ui / max(cfg.samples_per_symbol, 1), 2e-12)

    with Desktop(version=aedt_version, non_graphical=non_graphical, new_desktop=True) as d:
        cir = Circuit(project="ChannelModuleRun", design="NexximChannel")
        nport = cir.modeler.components.create_touchstone_component(snp_path)
        vsrc = cir.modeler.components.components_catalog["Independent Sources:V_DC"].place("V_TX")
        gnd = cir.modeler.components.create_gnd()
        probe_rx = cir.modeler.components.create_voltage_probe("V_RX")

        if nport and len(nport.pins) >= 3:
            vsrc.pins[1].connect_to_component(nport.pins[0])
            vsrc.pins[0].connect_to_component(gnd.pins[0])
            probe_rx.pins[0].connect_to_component(nport.pins[2])

        setup = cir.create_setup(name="Nexxim_Transient", setup_type=cir.SETUPS.NexximTransient)
        setup.props["TransientData"] = [f"{t_step * 1e12:.3f}ps", f"{t_stop * 1e9:.4f}ns"]
        cir.analyze_setup("Nexxim_Transient")
        d.release_desktop(close_projects=False, close_desktop=False)