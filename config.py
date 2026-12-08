"""
Cấu hình trung tâm cho hệ thống mô phỏng SISO 64-QAM CP-OFDM trên kênh Rayleigh đa đường.
Đảm bảo tất cả các khối (Máy phát, Kênh truyền, Máy thu, Đánh giá) dùng chung một chuẩn tham số
và quy ước chuẩn hóa năng lượng (Es = 1, Parseval IFFT/FFT).
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple


@dataclass(frozen=True)
class SimulationConfig:
    """Tham số chuẩn cho mô phỏng Monte Carlo và dò tín hiệu (signal probing)."""

    # --- Tham số OFDM & điều chế 64-QAM ---
    n_fft: int = 64                  # Số sóng mang con (kích thước IFFT/FFT)
    n_cp: int = 16                   # Độ dài Cyclic Prefix (N_CP >= L - 1 để triệt ISI)
    modulation_order: int = 64       # Bậc điều chế M = 64 (64-QAM)
    bits_per_symbol: int = 6         # k_b = log2(64) = 6 bit/symbol

    # --- Tham số kênh truyền Rayleigh đa đường ---
    channel_profile: str = "exp_L8"  # 'exp_L8' (chuẩn benchmark), 'brief_L3' (3 đường), 'flat_L1'
    num_taps: int = 8                # Số đường đa đường L (mặc định L = 8 cho exp_L8)
    pdp_decay_beta: float = 2.0      # Hệ số suy giảm hàm mũ beta cho Power Delay Profile

    # --- Tham số quét SNR (Es / N0 tính theo dB) ---
    snr_db_start: float = 0.0
    snr_db_stop: float = 40.0
    snr_db_step: float = 2.0         # Quét 0:2:40 dB (chứa toàn bộ mốc benchmark 0:4:40 dB)

    # --- Tham số Monte Carlo thích nghi (Adaptive Monte Carlo) ---
    min_frames: int = 3000           # Tối thiểu 3.000 khung OFDM/mức SNR (1.152.000 bit)
    max_frames: int = 18000          # Giới hạn tối đa khung OFDM tại SNR cao để đường cong mượt
    target_bit_errors: int = 250     # Điều kiện dừng sớm sau min_frames nếu đủ số bit lỗi
    batch_frames: int = 1500         # Kích thước mỗi lô vector hóa để tối ưu RAM và tốc độ

    # --- Tham số dò dạng sóng & tương tác khối ---
    probe_snr_db: float = 20.0       # Mức SNR tiêu biểu để vẽ Atlas biến đổi tín hiệu
    probe_burst_symbols: int = 4     # Số symbol OFDM liên tiếp trong 1 burst để thấy rõ ISI ở biên CP
    constellation_frames: int = 40   # Số khung OFDM để vẽ đám mây chòm sao (40 * 64 = 2.560 symbol)

    # --- Hạt giống ngẫu nhiên (đảm bảo tái lập kết quả) ---
    seed: int = 2026

    # --- Đường dẫn thư mục kết quả ---
    project_root: Path = field(default_factory=lambda: Path(__file__).resolve().parent)

    @property
    def results_dir(self) -> Path:
        return self.project_root / "results"

    @property
    def snr_db_grid(self) -> Tuple[float, ...]:
        count = int(round((self.snr_db_stop - self.snr_db_start) / self.snr_db_step)) + 1
        return tuple(round(self.snr_db_start + i * self.snr_db_step, 4) for i in range(count))


# Bảng mốc kiểm chứng chuẩn (Ground-truth Benchmarks từ đặc tả N=64, N_CP=16, L=8, beta=2.0)
GROUND_TRUTH_BENCHMARKS = {
    0.0:  {"mse_theory": 0.5963, "ber_biased": 0.387, "ber_unbiased": 0.380, "ser_unbiased": 0.929},
    8.0:  {"mse_theory": 0.2632, "ber_biased": 0.248, "ber_unbiased": 0.243, "ser_unbiased": 0.784},
    16.0: {"mse_theory": 0.0807, "ber_biased": 0.104, "ber_unbiased": 0.102, "ser_unbiased": 0.420},
    20.0: {"mse_theory": 0.0408, "ber_biased": 0.053, "ber_unbiased": 0.051, "ser_unbiased": 0.225},
    28.0: {"mse_theory": 0.0093, "ber_biased": 0.010, "ber_unbiased": 0.010, "ser_unbiased": 0.046},
    36.0: {"mse_theory": 0.0019, "ber_biased": 0.0017, "ber_unbiased": 0.0017, "ser_unbiased": 0.0079},
    40.0: {"mse_theory": 0.0009, "ber_biased": 0.00072, "ber_unbiased": 0.00070, "ser_unbiased": 0.0033},
}
