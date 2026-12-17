"""CLI entrypoint for model-weight-provenance-verifier."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from .core import (
    ProvenanceFormatError,
    build_safetensors_bytes,
    verify_safetensors_bytes,
)


def _demo_cases() -> List[Dict[str, Any]]:
    valid_bytes = build_safetensors_bytes(
        {"attn.q": ("F16", (2, 2), b"\x00" * 8)},
        metadata={"format": "pt", "source": "verified-ci"},
    )
    valid_sha = hashlib.sha256(valid_bytes).hexdigest()
    bad_pickle = b"\x80\x04\x95\x10\x00\x00\x00\x00\x00\x00\x00cos\nsystem\n."
    return [
        {
            "case": "verified_safetensors",
            "report": verify_safetensors_bytes(valid_bytes, "model.safetensors", expected_sha256=valid_sha).to_dict(),
        },
        {
            "case": "pickle_rce_payload",
            "report": verify_safetensors_bytes(bad_pickle, "adapter.bin").to_dict(),
        },
    ]


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="model-weight-provenance-verifier",
        description="Verify Safetensors headers, SHA-256 digests, and pickle-free weight safety.",
    )
    parser.add_argument("--demo", action="store_true", help="Run built-in Safetensors vs pickle RCE verification demos")
    parser.add_argument("--input", type=str, help="Path to a .safetensors or weight file to inspect")
    parser.add_argument("--sha256", type=str, default=None, help="Expected hex SHA-256 digest")
    args = parser.parse_args(argv)

    if args.demo:
        print(json.dumps({"demo": True, "results": _demo_cases()}, indent=2))
        return 0

    if not args.input:
        parser.error("Provide --input <weights.safetensors> or --demo")

    try:
        path = Path(args.input)
        raw = path.read_bytes()
        rep = verify_safetensors_bytes(raw, filename=path.name, expected_sha256=args.sha256)
    except (OSError, ProvenanceFormatError) as exc:
        print(json.dumps({"error": str(exc)}, indent=2), file=sys.stderr)
        return 1

    print(json.dumps(rep.to_dict(), indent=2))
    return 0 if rep.approved else 1


if __name__ == "__main__":
    raise SystemExit(main())
