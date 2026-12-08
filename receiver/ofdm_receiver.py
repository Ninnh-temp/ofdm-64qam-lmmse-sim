"""
Bộ thu OFDM: Tách chuỗi burst, loại bỏ khoảng bảo vệ Cyclic Prefix (CP) và thực hiện FFT.
Quy ước chuẩn: dùng np.fft.fft (không chia hệ số) khớp với np.fft.ifft (chia N) ở máy phát.
"""

from typing import Tuple
import numpy as np


def ofdm_demodulate(
    rx_signal: np.ndarray,
    n_fft: int = 64,
    n_cp: int = 16,
    num_symbols: int = 1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Loại bỏ Cyclic Prefix và chuyển tín hiệu về miền tần số bằng N-point FFT.

    Tham số:
        rx_signal: Tín hiệu thu miền thời gian kích thước (..., num_symbols * (n_fft + n_cp))
                   hoặc đã tách sẵn (..., n_fft + n_cp) khi num_symbols == 1.
        n_fft: Số sóng mang con N.
        n_cp: Độ dài Cyclic Prefix cần cắt bỏ ở đầu mỗi symbol OFDM.
        num_symbols: Số symbol OFDM liên tiếp trong mỗi burst (mặc định 1).

    Trả về:
        rx_cp_discarded: Đoạn CP bị cắt bỏ (chứa phần lớn ISI) để phục vụ chẩn đoán dạng sóng.
        rx_no_cp: Phần dữ liệu hữu ích độ dài N trong miền thời gian.
        Y_freq: Tín hiệu miền tần số sau FFT Y[k] = H[k]*X[k] + W[k] (khi N_CP >= L - 1).
    """
    arr = np.asarray(rx_signal, dtype=np.complex128)
    sym_len = n_fft + n_cp

    if num_symbols > 1:
        expected_len = num_symbols * sym_len
        if arr.shape[-1] != expected_len:
            raise ValueError(
                f"Độ dài burst ({arr.shape[-1]}) không khớp num_symbols * (N + N_CP) = {expected_len}."
            )
        framed = arr.reshape(*arr.shape[:-1], num_symbols, sym_len)
    else:
        if arr.shape[-1] != sym_len:
            raise ValueError(f"Độ dài symbol ({arr.shape[-1]}) không khớp N + N_CP = {sym_len}.")
        framed = arr

    rx_cp_discarded = framed[..., :n_cp]
    rx_no_cp = framed[..., n_cp : n_cp + n_fft]
    Y_freq = np.fft.fft(rx_no_cp, n=n_fft, axis=-1)

    return rx_cp_discarded, rx_no_cp, Y_freq
