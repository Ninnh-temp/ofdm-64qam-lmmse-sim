"""Gói mô hình kênh truyền (Channel): Fading Rayleigh đa đường và nhiễu trắng cộng AWGN."""

from .awgn import add_awgn
from .rayleigh import (
    apply_multipath_channel,
    decompose_burst_isi,
    generate_rayleigh_channel,
    get_pdp,
)

__all__ = [
    "get_pdp",
    "generate_rayleigh_channel",
    "apply_multipath_channel",
    "decompose_burst_isi",
    "add_awgn",
]
