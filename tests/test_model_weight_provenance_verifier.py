"""Unit tests for model-weight-provenance-verifier."""
import hashlib
import io
import json
import struct
import tempfile
import unittest
import zipfile
from contextlib import redirect_stdout
from pathlib import Path

from model_weight_provenance_verifier import (
    ProvenanceFormatError,
    build_safetensors_bytes,
    verify_safetensors_bytes,
    verify_shard_manifest,
)
from model_weight_provenance_verifier.cli import main as cli_main


class TestModelWeightProvenanceVerifier(unittest.TestCase):
    def test_valid_safetensors_passes_with_digest(self) -> None:
        raw = build_safetensors_bytes(
            {
                "embed": ("F32", (2, 2), b"\x00" * 16),
                "head": ("BF16", (2, 1), b"\x01" * 4),
            },
            metadata={"format": "pt"},
        )
        sha = hashlib.sha256(raw).hexdigest()
        rep = verify_safetensors_bytes(raw, "model.safetensors", expected_sha256=sha)
        self.assertTrue(rep.approved)
        self.assertTrue(rep.pickle_free)
        self.assertEqual(rep.tensor_count, 2)
        self.assertEqual(rep.risk_score, 0)

    def test_blocks_raw_pickle_and_torch_zip_gadgets(self) -> None:
        pkl_bytes = b"\x80\x04cos\nsystem\n."
        rep1 = verify_safetensors_bytes(pkl_bytes, "weights.bin")
        self.assertFalse(rep1.approved)
        self.assertFalse(rep1.pickle_free)
        codes1 = {f.code for f in rep1.findings}
        self.assertIn("PICKLE_PROTOCOL_MAGIC_DETECTED", codes1)
        self.assertIn("MALICIOUS_PICKLE_GADGET", codes1)

        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("archive/data.pkl", b"\x80\x02cposix\nsystem\n.")
        rep2 = verify_safetensors_bytes(buf.getvalue(), "model.safetensors")
        self.assertFalse(rep2.approved)
        self.assertIn("TORCH_ZIP_PICKLE_ARCHIVE", {f.code for f in rep2.findings})

    def test_blocks_malformed_safetensors_header_oom_and_overlap(self) -> None:
        oom_header = struct.pack("<Q", 999_999_999) + b"{}"
        rep_oom = verify_safetensors_bytes(oom_header)
        self.assertFalse(rep_oom.approved)
        self.assertIn("HEADER_LENGTH_OUT_OF_BOUNDS", {f.code for f in rep_oom.findings})

        bad_hdr = json.dumps(
            {
                "a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
                "b": {"dtype": "F32", "shape": [2], "data_offsets": [4, 12]},
            }
        ).encode("utf-8")
        overlap_bytes = struct.pack("<Q", len(bad_hdr)) + bad_hdr + (b"\x00" * 12)
        rep_ov = verify_safetensors_bytes(overlap_bytes)
        self.assertFalse(rep_ov.approved)
        self.assertIn("OVERLAPPING_TENSOR_OFFSETS", {f.code for f in rep_ov.findings})

    def test_detects_sha256_mismatch(self) -> None:
        raw = build_safetensors_bytes({"w": ("U8", (4,), b"abcd")})
        rep = verify_safetensors_bytes(raw, expected_sha256="0" * 64)
        self.assertFalse(rep.approved)
        self.assertIn("SHA256_DIGEST_MISMATCH", {f.code for f in rep.findings})

    def test_verifies_multi_shard_manifest_and_detects_missing_shard(self) -> None:
        s1 = build_safetensors_bytes({"layer1": ("F16", (2,), b"\x00" * 4)})
        s2 = build_safetensors_bytes({"layer2": ("F16", (2,), b"\x00" * 4)})
        idx = {"weight_map": {"layer1": "model-00001.safetensors", "layer2": "model-00002.safetensors"}}
        digests = {
            "model-00001.safetensors": hashlib.sha256(s1).hexdigest(),
            "model-00002.safetensors": hashlib.sha256(s2).hexdigest(),
        }
        ok = verify_shard_manifest(idx, {"model-00001.safetensors": s1, "model-00002.safetensors": s2}, digests)
        self.assertTrue(ok.approved)
        self.assertEqual(ok.tensor_count, 2)

        missing = verify_shard_manifest(idx, {"model-00001.safetensors": s1}, digests)
        self.assertFalse(missing.approved)
        self.assertIn("MISSING_SHARD_FILE", {f.code for f in missing.findings})

    def test_invalid_bytes_type_raises(self) -> None:
        with self.assertRaises(ProvenanceFormatError):
            verify_safetensors_bytes("not-bytes")  # type: ignore[arg-type]

    def test_cli_demo_and_input_file(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main(["--demo"])
        self.assertEqual(code, 0)
        out = json.loads(buf.getvalue())
        self.assertTrue(out["results"][0]["report"]["approved"])
        self.assertFalse(out["results"][1]["report"]["approved"])

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "w.safetensors"
            raw = build_safetensors_bytes({"w": ("F16", (1, 2), b"\x00" * 4)})
            p.write_bytes(raw)
            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                code2 = cli_main(["--input", str(p), "--sha256", hashlib.sha256(raw).hexdigest()])
            self.assertEqual(code2, 0)
            self.assertTrue(json.loads(buf2.getvalue())["approved"])
