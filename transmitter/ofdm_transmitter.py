"""
Bộ phát OFDM (IFFT + chèn Cyclic Prefix + ghép chuỗi burst nhiều symbol liên tiếp).
Quy ước chuẩn: dùng np.fft.ifft (có hệ số 1/N) tại máy phát nên công suất miền thời gian
trung bình bằng E{|x[n]|^2} = Es / N = 1 / N theo định lý Parseval.
"""

from typing import Tuple
import numpy as np


def ofdm_modulate(freq_symbols: np.ndarray, n_cp: int = 16) -> Tuple[np.ndarray, np.ndarray]:
    """
    Chuyển các ký hiệu miền tần số X[k] sang miền thời gian bằng IFFT và chèn Cyclic Prefix (CP).

    Tham số:
        freq_symbols: Mảng complex kích thước (..., N) chứa các ký hiệu 64-QAM trên N sóng mang con.
        n_cp: Độ dài tiền tố vòng (Cyclic Prefix). Cho phép n_cp = 0 để khảo sát hiện tượng ISI.

    Trả về:
        x_td: Tín hiệu OFDM miền thời gian sau IFFT, kích thước (..., N).
        x_cp: Tín hiệu OFDM sau khi chèn CP ở đầu, kích thước (..., N + n_cp).
    """
    if n_cp < 0:
        raise ValueError(f"Độ dài CP phải >= 0, nhận được {n_cp}.")

    x_td = np.fft.ifft(freq_symbols, axis=-1)

    if n_cp > 0:
        # Sao chép n_cp mẫu cuối của symbol OFDM đưa lên đầu làm khoảng bảo vệ vòng
        cp = x_td[..., -n_cp:]
        x_cp = np.concatenate([cp, x_td], axis=-1)
    else:
        x_cp = x_td.copy()

    return x_td, x_cp


def serialize_burst(x_cp_frames: np.ndarray) -> np.ndarray:
    """
    Ghép nối liên tiếp nhiều symbol OFDM thành một luồng tín hiệu miền thời gian liên tục (burst).
    Cho phép quan sát trực tiếp hiện tượng đuôi của symbol (m-1) tràn vào khoảng CP của symbol m (ISI).

    Tham số:
        x_cp_frames: Mảng kích thước (num_bursts, num_symbols, n_fft + n_cp)
                     hoặc (num_symbols, n_fft + n_cp).

    Trả về:
        Luồng tín hiệu liên tục kích thước (..., num_symbols * (n_fft + n_cp)).
    """
    arr = np.asarray(x_cp_frames)
    if arr.ndim < 2:
        raise ValueError("Cần ít nhất 2 chiều (num_symbols, symbol_len) để ghép burst.")
    lead = arr.shape[:-2]
    total_len = arr.shape[-2] * arr.shape[-1]
    return arr.reshape(*lead, total_len)
