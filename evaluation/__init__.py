"""
Gói đánh giá hiệu năng (Evaluation): tính BER/SER/MSE thực nghiệm, công thức lý thuyết
chính xác (AWGN & Rayleigh), PAPR/PSD, vẽ bộ đồ thị tương tác và sinh trang HTML tương tác.
"""

from .metrics import (
    compute_ber,
    compute_mse,
    compute_papr_db,
    compute_psd_welch,
    compute_ser,
    theoretical_64qam_awgn,
    theoretical_64qam_rayleigh,
    theoretical_lmmse_mse_rayleigh,
)

__all__ = [
    "compute_ber",
    "compute_ser",
    "compute_mse",
    "compute_papr_db",
    "compute_psd_welch",
    "theoretical_lmmse_mse_rayleigh",
    "theoretical_64qam_awgn",
    "theoretical_64qam_rayleigh",
]
