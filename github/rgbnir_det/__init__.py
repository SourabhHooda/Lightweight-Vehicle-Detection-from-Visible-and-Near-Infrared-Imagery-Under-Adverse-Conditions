"""rgbnir_det: leakage-free RGB / RGB-NIR vehicle detection experiments on IDD-AW."""

import sys

from . import acm_fusion

__version__ = "1.0.0"

# Checkpoints of the ACM models were pickled while the module was importable as
# the top-level name `acm_fusion`; register the alias so released weights load.
sys.modules.setdefault("acm_fusion", acm_fusion)
