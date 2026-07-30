"""Offline token-directed rank certification for the isolated experiment.

The package deliberately keeps three concepts separate:

* a shadow centre produced from the Q8FP2 base and cumulative rank metadata;
* an analytical uncertainty set around that centre; and
* captured authoritative backend values used only for validation/auditing.

Captured errors never silently shrink an analytical bound.
"""

from .final_down import (
    FinalDownCertificateResult,
    FinalDownToken,
    certify_final_down_token,
    nominal_final_down_vjp,
)
from .intervals import (
    CoordinateInterval,
    RMSNormL2Result,
    VocabularyCertificate,
    certify_vocabulary_coordinate,
    certify_vocabulary_l2,
    rmsnorm_coordinate_interval,
    rmsnorm_l2_bound,
)

__all__ = [
    "CoordinateInterval",
    "FinalDownCertificateResult",
    "FinalDownToken",
    "RMSNormL2Result",
    "VocabularyCertificate",
    "certify_final_down_token",
    "certify_vocabulary_coordinate",
    "certify_vocabulary_l2",
    "nominal_final_down_vjp",
    "rmsnorm_coordinate_interval",
    "rmsnorm_l2_bound",
]
