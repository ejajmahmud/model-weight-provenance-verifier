"""Model Weight Provenance Verifier: audits Safetensors headers, pickle safety, and SHA-256 manifests."""
from .core import (
    DTYPE_BYTE_SIZES,
    ProvenanceFinding,
    ProvenanceFormatError,
    ProvenancePolicy,
    ProvenanceReport,
    TensorMeta,
    build_safetensors_bytes,
    inspect_for_pickle_risk,
    verify_safetensors_bytes,
    verify_shard_manifest,
)

__version__ = "0.1.0"
__all__ = [
    "DTYPE_BYTE_SIZES",
    "ProvenanceFinding",
    "ProvenanceFormatError",
    "ProvenancePolicy",
    "ProvenanceReport",
    "TensorMeta",
    "build_safetensors_bytes",
    "inspect_for_pickle_risk",
    "verify_safetensors_bytes",
    "verify_shard_manifest",
]
