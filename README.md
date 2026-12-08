# SISO 64-QAM CP-OFDM Simulation over Multipath Rayleigh Fading

End-to-end discrete-time complex baseband simulation of a **SISO 64-QAM CP-OFDM** communication system over **multipath Rayleigh fading + AWGN**, analyzing block-to-block signal interactions, stage-by-stage waveform/spectrum/constellation transformations, and **BER / SER / MSE** performance across `SNR = 0–40 dB`.

## Key Features

- **Modular DSP Pipeline:**
  - `transmitter/`: Random bitstream generation (`generate_bits.py`), Gray-coded unit-energy 64-QAM (`qam64.py`, $E_s = 1$), $N$-point IFFT + Cyclic Prefix insertion & multi-symbol burst framing (`ofdm_transmitter.py`).
  - `channel/`: Normalized multipath Rayleigh channel (`rayleigh.py`, supporting $L=8$ exponential PDP $\beta=2.0$, $L=3$ 3-path model, and $L=1$ flat fading + exact previous-symbol ISI decomposition) and Parseval-calibrated complex AWGN (`awgn.py`, $\sigma_w^2 = N_0 / N$).
  - `receiver/`: CP removal & $N$-point FFT (`ofdm_receiver.py`), Perfect / Pilot LS / Pilot LMMSE channel estimation (`channel_estimation.py`), and unified `No-Eq`, `ZF`, `Biased LMMSE`, and `Unbiased LMMSE` equalizer bank (`equalizers.py`).
  - `pipeline/`: Unified `SystemTrace` telemetry capture and adaptive Monte Carlo sweep engine (`simulator.py`).
  - `evaluation/`: Exact closed-form AWGN & Rayleigh BER/SER/MSE metrics (`metrics.py`), scientific plotting (`plot_results.py`, `generate_report_figures.py`), and a standalone HTML5 interactive explorer (`interactive_explorer.py`).
- **Physics & Benchmark Verification (`tests/test_verification.py`):** 7 automated `pytest` invariants verifying 64-QAM Gray adjacency & unit power, ideal OFDM loopback, Parseval power/AWGN scaling, multi-symbol CP circularization / ISI confinement, Rayleigh channel statistics ($L=8$ & $L=3$), closed-form LMMSE MSE $\frac{1}{\gamma}e^{1/\gamma}E_1(1/\gamma)$, and ground-truth numerical benchmarks.

## Quick Start

```powershell
# 1. Create and activate virtual environment
uv venv .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt

# 2. Run physics & benchmark verification tests
.venv\Scripts\pytest.exe -v

# 3. Run full Monte Carlo simulation, waveform figures & interactive HTML5 explorer
.venv\Scripts\python.exe main.py
```

Open `results/interactive_signal_explorer.html` in any browser to interactively adjust SNR, channel taps (`L = 8, 3, 1, AWGN`), Cyclic Prefix length (`N_CP = 0, 3, 7, 16`), and equalizers.

## Outputs (`results/`)

- **CSVs:** `simulation_metrics.csv`, `ber_results.csv`, `ser_results.csv`
- **Figures:** `fig1_waveform_pipeline_atlas.png`, `fig2_constellation_evolution.png`, `fig3_subsystem_interactions.png`, `fig4_monte_carlo_summary.png`, `BER_vs_SNR.png`, `SER_vs_SNR.png`, `MSE_vs_SNR.png`, plus `report_figures/`
- **Interactive Explorer:** `interactive_signal_explorer.html`
