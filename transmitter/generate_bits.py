"""
Bộ sinh chuỗi bit nhị phân ngẫu nhiên cho máy phát OFDM 64-QAM.
Hỗ trợ sinh đồng thời nhiều khung (frame) hoặc nhiều symbol liên tiếp trong một burst.
"""

from typing import Optional
import numpy as np


def generate_bits(
    num_frames: int,
    n_fft: int = 64,
    bits_per_symbol: int = 6,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Sinh chuỗi bit nhị phân độc lập, phân bố đều P(0) = P(1) = 0.5.

    Tham số:
        num_frames: Số symbol OFDM cần sinh.
        n_fft: Số sóng mang con trên mỗi symbol OFDM (mặc định 64).
        bits_per_symbol: Số bit trên mỗi ký hiệu điều chế (64-QAM -> 6 bit).
        rng: Bộ sinh số ngẫu nhiên NumPy (để tái lập kết quả).

    Trả về:
        Mảng uint8 kích thước (num_frames, n_fft * bits_per_symbol) chứa các giá trị {0, 1}.
    """
    generator = rng if rng is not None else np.random.default_rng()
    total_bits_per_frame = n_fft * bits_per_symbol
    return generator.integers(0, 2, size=(num_frames, total_bits_per_frame), dtype=np.uint8)
