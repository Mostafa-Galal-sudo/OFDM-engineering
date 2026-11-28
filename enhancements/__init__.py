"""OFDM Enhancement Modules - Top 10 Enhancements

This package contains all 10 enhancement modules for the OFDM physical
layer simulation project. Each module implements one enhancement from the
top 10 suggestions list.

Enhancements:
1. FEC (Forward Error Correction) - Convolutional code
2. Improved Channel Estimation - MMSE + Pilot Interpolation
3. Enhanced CFO Compensation - Frequency-domain tracking
4. Higher-Order Modulation - 16-QAM, 64-QAM
5. MIMO - Multiple Input Multiple Output
6. OFDM-IM - Index Modulation
7. Turbo Decoding - Iterative decoding
8. Adaptive Modulation and Coding (AMC)
9. OFDMA - Multi-user OFDM
10. ML Channel Estimation - Neural network-based
"""

__version__ = "1.0.0"
__author__ = "Mostafa Galal"

# Import all enhancement modules
from . import fec
from . import mmse_estimator
from . import cfo_tracking
from . import higher_order_mod
from . import mimo
from . import ofdm_im
from . import turbo
from . import amc
from . import ofdma
from . import ml_estimator

__all__ = [
    "fec",
    "mmse_estimator", 
    "cfo_tracking",
    "higher_order_mod",
    "mimo",
    "ofdm_im",
    "turbo",
    "amc",
    "ofdma",
    "ml_estimator",
]