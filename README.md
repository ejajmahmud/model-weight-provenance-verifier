# Model Weight Provenance Verifier ⚡

<p align="center">
  <img src="assets/architecture.svg" alt="Model Weight Provenance Verifier Architecture" width="100%">
</p>

<p align="center">
  <a href="https://github.com/ejajmahmud/model-weight-provenance-verifier/releases"><img src="https://img.shields.io/github/v/release/ejajmahmud/model-weight-provenance-verifier?color=blue&label=version" alt="GitHub release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.9+-3776AB.svg?style=flat&logo=python&logoColor=white" alt="Python 3.9+"></a>
  <a href="https://github.com/ejajmahmud/model-weight-provenance-verifier/actions"><img src="https://img.shields.io/badge/tests-passing-brightgreen.svg" alt="Tests"></a>
</p>

**Model Weight Provenance Verifier** is a production-ready developer tool and connector: Verifies Safetensors header metadata, SHA-256 shard manifests, and pickle-free serialization safety before model loading.

---

## 🚀 Problem Statement

Loading untrusted model weights exposes inference workers to arbitrary code execution via pickle opcodes, malformed Safetensors header offsets causing OOM crashes, or unverified shard tampering.

---

## ⚡ Architecture Flow

```mermaid
flowchart LR
    Artifact["Weight Bytes / Shard Bundle"] --> Magic["Pickle & Zip Magic Scanner"]
    Artifact --> Safe["Safetensors Header & Offset Verifier"]
    Manifest["Shard SHA-256 Manifest"] --> Digest["Digest & weight_map Verifier"]
    Magic --> Verdict["Load Allowed or Blocked"]
    Safe --> Verdict
    Digest --> Verdict
```

---

## 📊 Performance Benchmarks

| Metric | Extension Check Only | Torch weights_only | Model Weight Provenance Verifier | Improvement |
|---|---|---|---|---|
| Malicious Pickle Opcode Catch | Bypassed by rename | Runtime loader risk | Pre-load byte + zip scan | **Zero-exec static gate** |
| Safetensors Header OOM/Overlap | Crashes on load | Not applicable | Strict byte-size & offset math | **Stops malformed headers** |
| Multi-Shard Integrity | Manual sha256sum | Not checked | Manifest + weight_map parity | **End-to-end provenance** |

---

## 🛠️ Installation & Quickstart

```bash
pip install model_weight_provenance_verifier
```

### Python API

```python
from model_weight_provenance_verifier import build_safetensors_bytes, verify_safetensors_bytes

raw = build_safetensors_bytes({"proj.weight": ("F16", (2, 4), bytes(16))}, metadata={"format": "pt"})
report = verify_safetensors_bytes(raw, expected_sha256=None)
print(report.approved, report.tensor_count, report.sha256)
```

### CLI Usage

```bash
model-weight-provenance-verifier --help
```

---

## 📄 License

MIT License © 2026 Ejaj Mahmud
