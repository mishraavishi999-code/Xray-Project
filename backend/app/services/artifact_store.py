"""Trusted, SHA-256 verified artifact loader (zero runtime training or uploads)."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib

ROOT_DIR = Path(__file__).resolve().parents[3]


@dataclass
class LoadedArtifact:
    model_id: str
    metadata: dict[str, Any]
    pipeline: Any


class ArtifactIntegrityError(RuntimeError):
    """Raised when a manifest or serialized pipeline fails trust/checksum checks."""


class TrustedArtifactStore:
    """Loads pre-trained pipelines strictly from a checksum-verified local manifest."""

    def __init__(self, artifacts_dir: Path) -> None:
        self.artifacts_dir = artifacts_dir.resolve()
        self.manifest_path = self.artifacts_dir / "manifest.json"
        self.manifest: dict[str, Any] = {}
        self.artifacts: dict[str, LoadedArtifact] = {}
        self.linear_reference: Any = None
        self.loaded: bool = False

    @staticmethod
    def _sha256(path: Path) -> str:
        h = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()

    def load_all(self) -> None:
        if not self.manifest_path.is_file():
            raise ArtifactIntegrityError(f"Missing trusted manifest: {self.manifest_path}")

        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        loaded_map: dict[str, LoadedArtifact] = {}

        for entry in manifest.get("models", []):
            model_id = entry["model_id"]
            rel_path = Path(entry["artifact_path"])
            candidate = (ROOT_DIR / rel_path).resolve()
            # Prevent path traversal outside trusted artifacts directory
            try:
                candidate.relative_to(self.artifacts_dir)
            except ValueError as exc:
                raise ArtifactIntegrityError(
                    f"Untrusted artifact path outside {self.artifacts_dir}: {candidate}"
                ) from exc

            if not candidate.is_file():
                raise ArtifactIntegrityError(f"Missing model artifact: {candidate}")

            actual_hash = self._sha256(candidate)
            if actual_hash != entry["sha256"]:
                raise ArtifactIntegrityError(
                    f"SHA-256 mismatch for {model_id}: expected {entry['sha256']}, got {actual_hash}"
                )

            pipeline = joblib.load(candidate)
            loaded_map[model_id] = LoadedArtifact(
                model_id=model_id,
                metadata=entry,
                pipeline=pipeline,
            )

        ref_path = (self.artifacts_dir / "cleveland_linear_reference.joblib").resolve()
        if ref_path.is_file():
            self.linear_reference = joblib.load(ref_path)

        self.manifest = manifest
        self.artifacts = loaded_map
        self.loaded = True

    def list_models(self) -> list[dict[str, Any]]:
        return [item.metadata for item in self.artifacts.values()]

    def get_model(self, model_id: str) -> LoadedArtifact:
        if model_id not in self.artifacts:
            raise KeyError(model_id)
        return self.artifacts[model_id]
