"""
Khối ước lượng kênh (Channel Estimation / CSI) cho máy thu OFDM.

Hỗ trợ 3 chế độ để khảo sát sự tương tác giữa sai số ước lượng kênh và bộ cân bằng:
1. 'perfect': Biết chính xác H[k] (Perfect CSI, sigma_e^2 = 0) - mốc chuẩn lý thuyết.
2. 'pilot_ls': Ước lượng Least-Squares (LS) từ symbol hoa tiêu (pilot) có nhiễu AWGN:
       H_LS[k] = H[k] + W_p[k],  sigma_e^2 = 1 / gamma_pilot.
3. 'pilot_lmmse': Lọc Wiener/LMMSE miền tần số tận dụng ma trận hiệp phương sai kênh R_HH
   do độ trải trễ đa đường hữu hạn (L << N), giúp triệt mạnh nhiễu ước lượng kênh.
"""

from typing import Optional, Tuple
import numpy as np


def compute_channel_covariance(n_fft: int, pdp: np.ndarray) -> np.ndarray:
    """
    Tính ma trận hiệp phương sai tần số R_HH = E{H * H^H} = F_L * diag(pdp) * F_L^H
    với F_L là ma trận con DFT kích thước (N x L).
    """
    pdp_arr = np.asarray(pdp, dtype=np.float64)
    num_taps = pdp_arr.size
    k = np.arange(n_fft, dtype=np.float64)[:, None]
    l = np.arange(num_taps, dtype=np.float64)[None, :]
    F_L = np.exp(-1j * 2.0 * np.pi * k * l / n_fft)
    return (F_L * pdp_arr[None, :]) @ F_L.conj().T


def estimate_channel(
    H_true: np.ndarray,
    pdp: np.ndarray,
    snr_linear: float,
    mode: str = "perfect",
    pilot_boost_db: float = 0.0,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, float]:
    """
    Tạo ước lượng đáp ứng kênh H_hat[k] và phương sai sai số ước lượng trung bình sigma_e^2.

    Tham số:
        H_true: Đáp ứng tần số thực của kênh kích thước (..., N).
        pdp: Phân bố công suất theo độ trễ (Power Delay Profile).
        snr_linear: SNR tuyến tính (Es / N0) của hệ thống.
        mode: 'perfect', 'pilot_ls', hoặc 'pilot_lmmse'.
        pilot_boost_db: Độ tăng công suất pilot so với dữ liệu (dB, mặc định 0 dB).
        rng: Bộ sinh số ngẫu nhiên NumPy.

    Trả về:
        H_hat: Đáp ứng kênh ước lượng cùng kích thước với H_true.
        sigma_e2: Phương sai sai số ước lượng trung bình E{|H - H_hat|^2} trên mỗi sóng mang con.
    """
    H = np.asarray(H_true, dtype=np.complex128)
    if mode == "perfect":
        return H.copy(), 0.0

    generator = rng if rng is not None else np.random.default_rng()
    pilot_snr_linear = snr_linear * (10.0 ** (pilot_boost_db / 10.0))
    sigma_ls2 = 1.0 / pilot_snr_linear

    # Ước lượng LS từ pilot trực giao đơn vị năng lượng: H_LS[k] = H[k] + E[k], E[k] ~ CN(0, 1/gamma_p)
    std_dim = np.sqrt(sigma_ls2 / 2.0)
    pilot_noise = (
        generator.standard_normal(H.shape) + 1j * generator.standard_normal(H.shape)
    ) * std_dim
    H_ls = H + pilot_noise

    if mode == "pilot_ls":
        return H_ls, float(sigma_ls2)

    if mode == "pilot_lmmse":
        n_fft = H.shape[-1]
        R_hh = compute_channel_covariance(n_fft, pdp)
        # Bộ lọc Wiener miền tần số: W_ch = R_HH * (R_HH + sigma_ls^2 * I)^(-1)
        W_ch = np.linalg.solve((R_hh + sigma_ls2 * np.eye(n_fft)).T, R_hh.T).T
        H_lmmse = H_ls @ W_ch.T
        # Sai số ước lượng lý thuyết còn lại: (1/N) * Tr(R_HH - W_ch * R_HH)
        residual_cov = R_hh - W_ch @ R_hh
        sigma_e2 = float(np.real(np.trace(residual_cov)) / n_fft)
        return H_lmmse, max(sigma_e2, 0.0)

    raise ValueError(f"Chế độ ước lượng kênh không hợp lệ: '{mode}'.")
