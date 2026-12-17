"""Core binary Safetensors verifier, pickle opcode scanner, and SHA-256 shard manifest auditor."""
import hashlib
import io
import json
import struct
import zipfile
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple


DTYPE_BYTE_SIZES: Dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}
UNSAFE_EXTENSIONS: Tuple[str, ...] = (".pt", ".pth", ".bin", ".ckpt", ".pkl", ".pickle")
DANGEROUS_PICKLE_MODULES: Tuple[bytes, ...] = (
    b"posix\nsystem",
    b"os\nsystem",
    b"subprocess",
    b"builtins\neval",
    b"builtins\nexec",
    b"__builtin__\neval",
    b"nt\nsystem",
)
SEVERITY_WEIGHTS: Dict[str, int] = {"critical": 50, "high": 25, "medium": 10, "low": 3}


class ProvenanceFormatError(ValueError):
    """Raised when weight bytes or manifest structures cannot be parsed."""


@dataclass(frozen=True)
class ProvenancePolicy:
    """Guardrail policy for model weight verification."""

    max_header_bytes: int = 32 * 1024 * 1024
    require_metadata_format: bool = False
    allow_pickle_extensions: bool = False
    require_contiguous_offsets: bool = True


@dataclass(frozen=True)
class TensorMeta:
    """Parsed Safetensors tensor entry."""

    name: str
    dtype: str
    shape: Tuple[int, ...]
    data_start: int
    data_end: int


@dataclass(frozen=True)
class ProvenanceFinding:
    """Security or integrity finding on a weight artifact or manifest."""

    code: str
    severity: str
    target: str
    message: str

    def to_dict(self) -> Dict[str, str]:
        return {
            "code": self.code,
            "severity": self.severity,
            "target": self.target,
            "message": self.message,
        }


@dataclass(frozen=True)
class ProvenanceReport:
    """Verification result for Safetensors binary data or shard manifest."""

    approved: bool
    pickle_free: bool
    tensor_count: int
    sha256: str
    risk_score: int
    findings: Tuple[ProvenanceFinding, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "approved": self.approved,
            "pickle_free": self.pickle_free,
            "tensor_count": self.tensor_count,
            "sha256": self.sha256,
            "risk_score": self.risk_score,
            "finding_count": len(self.findings),
            "findings": [f.to_dict() for f in self.findings],
        }


def build_safetensors_bytes(
    tensors: Dict[str, Tuple[str, Tuple[int, ...], bytes]],
    metadata: Optional[Dict[str, str]] = None,
) -> bytes:
    """Construct valid binary Safetensors bytes (useful for fixtures and testing)."""
    header: Dict[str, Any] = {}
    if metadata is not None:
        header["__metadata__"] = dict(metadata)
    payload_parts: List[bytes] = []
    offset = 0
    for name, (dtype, shape, raw_bytes) in tensors.items():
        if dtype not in DTYPE_BYTE_SIZES:
            raise ProvenanceFormatError(f"Unsupported dtype '{dtype}'")
        end = offset + len(raw_bytes)
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [offset, end],
        }
        payload_parts.append(raw_bytes)
        offset = end

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    return struct.pack("<Q", len(header_bytes)) + header_bytes + b"".join(payload_parts)


def inspect_for_pickle_risk(raw_bytes: bytes, filename: str = "") -> List[ProvenanceFinding]:
    """Inspect file extension, magic bytes, and zip entries for pickle RCE risk."""
    findings: List[ProvenanceFinding] = []
    lower_name = filename.lower()
    if lower_name and any(lower_name.endswith(ext) for ext in UNSAFE_EXTENSIONS):
        findings.append(
            ProvenanceFinding(
                "UNSAFE_PICKLE_EXTENSION",
                "critical",
                filename,
                f"File '{filename}' uses unsafe pickle-capable extension",
            )
        )

    if len(raw_bytes) >= 2 and raw_bytes[0] == 0x80 and raw_bytes[1] in (2, 3, 4, 5):
        findings.append(
            ProvenanceFinding(
                "PICKLE_PROTOCOL_MAGIC_DETECTED",
                "critical",
                filename or "bytes",
                f"Raw pickle protocol v{raw_bytes[1]} header detected",
            )
        )

    if raw_bytes.startswith(b"PK\x03\x04"):
        try:
            with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
                pkl_entries = [n for n in zf.namelist() if n.endswith(".pkl")]
                if pkl_entries:
                    findings.append(
                        ProvenanceFinding(
                            "TORCH_ZIP_PICKLE_ARCHIVE",
                            "critical",
                            pkl_entries[0],
                            f"ZIP archive contains pickle payload(s): {pkl_entries}",
                        )
                    )
                    for entry in pkl_entries:
                        data = zf.read(entry)
                        for gadget in DANGEROUS_PICKLE_MODULES:
                            if gadget in data:
                                findings.append(
                                    ProvenanceFinding(
                                        "MALICIOUS_PICKLE_GADGET",
                                        "critical",
                                        entry,
                                        f"Dangerous pickle callable reference detected: {gadget.decode('ascii', 'ignore')}",
                                    )
                                )
        except zipfile.BadZipFile:
            findings.append(
                ProvenanceFinding("CORRUPT_ZIP_ARCHIVE", "high", filename or "bytes", "Malformed ZIP archive header")
            )

    for gadget in DANGEROUS_PICKLE_MODULES:
        if gadget in raw_bytes and not any(f.code == "MALICIOUS_PICKLE_GADGET" for f in findings):
            findings.append(
                ProvenanceFinding(
                    "MALICIOUS_PICKLE_GADGET",
                    "critical",
                    filename or "bytes",
                    f"Dangerous pickle callable sequence detected: {gadget.decode('ascii', 'ignore')}",
                )
            )
    return findings


def verify_safetensors_bytes(
    raw_bytes: bytes,
    filename: str = "model.safetensors",
    expected_sha256: Optional[str] = None,
    policy: Optional[ProvenancePolicy] = None,
) -> ProvenanceReport:
    """Verify Safetensors binary structure, tensor offset math, pickle safety, and SHA-256 digest."""
    if not isinstance(raw_bytes, (bytes, bytearray)):
        raise ProvenanceFormatError("raw_bytes must be bytes or bytearray")

    cfg = policy or ProvenancePolicy()
    data = bytes(raw_bytes)
    digest = hashlib.sha256(data).hexdigest()
    findings: List[ProvenanceFinding] = []

    if expected_sha256 is not None and not expected_sha256.strip().lower() == digest:
        findings.append(
            ProvenanceFinding(
                "SHA256_DIGEST_MISMATCH",
                "critical",
                filename,
                f"Expected SHA-256 {expected_sha256.lower()} but computed {digest}",
            )
        )

    pickle_findings = inspect_for_pickle_risk(data, filename)
    findings.extend(pickle_findings)
    if pickle_findings:
        score = min(100, sum(SEVERITY_WEIGHTS.get(f.severity, 5) for f in findings))
        return ProvenanceReport(False, False, 0, digest, score, tuple(findings))

    if len(data) < 8:
        findings.append(ProvenanceFinding("TRUNCATED_SAFETENSORS_HEADER", "critical", filename, "File smaller than 8-byte header length"))
        return ProvenanceReport(False, True, 0, digest, 50, tuple(findings))

    (header_len,) = struct.unpack("<Q", data[:8])
    if header_len == 0 or header_len > cfg.max_header_bytes:
        findings.append(
            ProvenanceFinding(
                "HEADER_LENGTH_OUT_OF_BOUNDS",
                "critical",
                filename,
                f"Header length {header_len} violates bounds (1..{cfg.max_header_bytes})",
            )
        )
        return ProvenanceReport(False, True, 0, digest, 50, tuple(findings))

    if 8 + header_len > len(data):
        findings.append(
            ProvenanceFinding(
                "TRUNCATED_SAFETENSORS_PAYLOAD",
                "critical",
                filename,
                f"Header length {header_len} exceeds total file size {len(data)}",
            )
        )
        return ProvenanceReport(False, True, 0, digest, 50, tuple(findings))

    try:
        header_obj = json.loads(data[8 : 8 + header_len].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        findings.append(ProvenanceFinding("INVALID_HEADER_JSON", "critical", filename, f"Header JSON decode failed: {exc}"))
        return ProvenanceReport(False, True, 0, digest, 50, tuple(findings))

    if not isinstance(header_obj, dict):
        findings.append(ProvenanceFinding("INVALID_HEADER_TYPE", "critical", filename, "Safetensors header must be a JSON object"))
        return ProvenanceReport(False, True, 0, digest, 50, tuple(findings))

    meta = header_obj.get("__metadata__")
    if meta is not None:
        if not isinstance(meta, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in meta.items()):
            findings.append(
                ProvenanceFinding("INVALID_METADATA_TYPES", "medium", "__metadata__", "__metadata__ must map strings to strings")
            )
    elif cfg.require_metadata_format:
        findings.append(
            ProvenanceFinding("MISSING_METADATA_FORMAT", "medium", "__metadata__", "Missing __metadata__ block")
        )

    payload_size = len(data) - (8 + header_len)
    spans: List[Tuple[int, int, str]] = []
    tensor_count = 0

    for t_name, t_info in header_obj.items():
        if t_name == "__metadata__":
            continue
        tensor_count += 1
        if not isinstance(t_info, dict):
            findings.append(ProvenanceFinding("INVALID_TENSOR_ENTRY", "critical", str(t_name), "Tensor metadata must be an object"))
            continue

        dtype = t_info.get("dtype")
        shape = t_info.get("shape")
        offsets = t_info.get("data_offsets")
        if dtype not in DTYPE_BYTE_SIZES:
            findings.append(ProvenanceFinding("UNSUPPORTED_TENSOR_DTYPE", "critical", t_name, f"Unsupported dtype '{dtype}'"))
            continue
        if not isinstance(shape, list) or not all(isinstance(d, int) and d >= 0 for d in shape):
            findings.append(ProvenanceFinding("INVALID_TENSOR_SHAPE", "critical", t_name, f"Invalid shape {shape}"))
            continue
        if not isinstance(offsets, list) or len(offsets) != 2 or not all(isinstance(o, int) for o in offsets):
            findings.append(ProvenanceFinding("INVALID_DATA_OFFSETS", "critical", t_name, f"Invalid data_offsets {offsets}"))
            continue

        start, end = offsets
        if start < 0 or end < start or end > payload_size:
            findings.append(
                ProvenanceFinding(
                    "OFFSET_OUT_OF_PAYLOAD_BOUNDS",
                    "critical",
                    t_name,
                    f"Offsets [{start}, {end}] exceed payload_size={payload_size}",
                )
            )
            continue

        elem_count = 1
        for dim in shape:
            elem_count *= dim
        expected_bytes = elem_count * DTYPE_BYTE_SIZES[dtype]
        if (end - start) != expected_bytes:
            findings.append(
                ProvenanceFinding(
                    "TENSOR_SIZE_MISMATCH",
                    "critical",
                    t_name,
                    f"Byte span {end - start} does not match shape*dtype={expected_bytes}",
                )
            )
        spans.append((start, end, t_name))

    spans.sort()
    cursor = 0
    for start, end, t_name in spans:
        if start < cursor:
            findings.append(
                ProvenanceFinding(
                    "OVERLAPPING_TENSOR_OFFSETS",
                    "critical",
                    t_name,
                    f"Tensor '{t_name}' offset {start} overlaps prior tensor ending at {cursor}",
                )
            )
        elif cfg.require_contiguous_offsets and start != cursor:
            findings.append(
                ProvenanceFinding(
                    "NON_CONTIGUOUS_TENSOR_GAP",
                    "high",
                    t_name,
                    f"Gap detected before '{t_name}' ({cursor} -> {start})",
                )
            )
        cursor = max(cursor, end)

    if cfg.require_contiguous_offsets and spans and cursor != payload_size:
        findings.append(
            ProvenanceFinding(
                "TRAILING_UNREFERENCED_BYTES",
                "high",
                filename,
                f"Safetensors payload contains {payload_size - cursor} trailing unreferenced bytes",
            )
        )

    score = min(100, sum(SEVERITY_WEIGHTS.get(f.severity, 5) for f in findings))
    approved = not any(f.severity in ("critical", "high") for f in findings)
    return ProvenanceReport(
        approved=approved,
        pickle_free=True,
        tensor_count=tensor_count,
        sha256=digest,
        risk_score=score,
        findings=tuple(findings),
    )


def verify_shard_manifest(
    index_json: Dict[str, Any],
    shards: Dict[str, bytes],
    expected_digests: Dict[str, str],
    policy: Optional[ProvenancePolicy] = None,
) -> ProvenanceReport:
    """Verify a multi-shard Safetensors model bundle against weight_map and SHA-256 digests."""
    if not isinstance(index_json, dict) or not isinstance(shards, dict) or not isinstance(expected_digests, dict):
        raise ProvenanceFormatError("index_json, shards, and expected_digests must be dicts")

    findings: List[ProvenanceFinding] = []
    weight_map = index_json.get("weight_map", {})
    if not isinstance(weight_map, dict) or not weight_map:
        raise ProvenanceFormatError("index_json.weight_map must be a non-empty dict")

    referenced_shards = set(weight_map.values())
    total_tensors = 0
    pickle_free = True
    manifest_hasher = hashlib.sha256()

    for shard_name in sorted(referenced_shards):
        if shard_name not in shards:
            findings.append(
                ProvenanceFinding("MISSING_SHARD_FILE", "critical", shard_name, f"Referenced shard '{shard_name}' is missing")
            )
            continue
        exp_sha = expected_digests.get(shard_name)
        if not exp_sha:
            findings.append(
                ProvenanceFinding("MISSING_EXPECTED_SHA256", "high", shard_name, f"No SHA-256 digest declared for '{shard_name}'")
            )
        sub_rep = verify_safetensors_bytes(shards[shard_name], filename=shard_name, expected_sha256=exp_sha, policy=policy)
        total_tensors += sub_rep.tensor_count
        if not sub_rep.pickle_free:
            pickle_free = False
        findings.extend(sub_rep.findings)
        manifest_hasher.update(f"{shard_name}:{sub_rep.sha256};".encode("utf-8"))

    score = min(100, sum(SEVERITY_WEIGHTS.get(f.severity, 5) for f in findings))
    approved = not any(f.severity in ("critical", "high") for f in findings)
    return ProvenanceReport(
        approved=approved,
        pickle_free=pickle_free,
        tensor_count=total_tensors,
        sha256=manifest_hasher.hexdigest(),
        risk_score=score,
        findings=tuple(findings),
    )
