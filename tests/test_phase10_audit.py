"""Phase 10 Independent QA, ML Reproducibility, Security, Privacy, and Deployment Audit."""
from __future__ import annotations

import hashlib
import json
import re
import unittest
from pathlib import Path

from backend.app.config import get_settings
from backend.app.services.research_service import ResearchDataService

ROOT = Path(__file__).resolve().parents[1]


class TestPhase10SystemAudit(unittest.TestCase):
    def test_ml_leakage_seeds_and_no_runtime_training(self) -> None:
        # 1. Verify benchmark_v2 and export_api_artifacts never read external hospital datasets
        for script_rel in ("src/benchmark_v2.py", "src/export_api_artifacts.py"):
            src_text = (ROOT / script_rel).read_text(encoding="utf-8")
            for forbidden in ("processed.hungarian.data", "processed.switzerland.data", "processed.va.data", "data/external"):
                self.assertNotIn(forbidden, src_text, f"Potential external leakage token '{forbidden}' in {script_rel}")

        # 2. Verify backend/app never performs model fitting (.fit() / GridSearchCV / RandomizedSearchCV)
        for py_file in (ROOT / "backend" / "app").rglob("*.py"):
            txt = py_file.read_text(encoding="utf-8")
            self.assertNotRegex(txt, r"\.fit\s*\(", f"Runtime .fit() call detected in {py_file}")
            self.assertNotIn("GridSearchCV", txt)

        # 3. Verify deterministic SEED=42 configuration metadata across versioned results
        bench_info = json.loads((ROOT / "results" / "benchmark_v2" / "experiment_info.json").read_text(encoding="utf-8"))
        cross_info = json.loads((ROOT / "results" / "cross_cohort_v2" / "experiment_info.json").read_text(encoding="utf-8"))
        self.assertEqual(bench_info["seed"], 42)
        self.assertEqual(cross_info["seed"], 42)

        # 4. Verify all 16 serving artifacts checksum cleanly
        art_manifest = json.loads((ROOT / "artifacts" / "api_v1" / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(len(art_manifest["models"]), 16)
        for m in art_manifest["models"]:
            p = ROOT / m["artifact_path"]
            self.assertTrue(p.is_file(), f"Missing artifact {p}")
            digest = hashlib.sha256(p.read_bytes()).hexdigest()
            self.assertEqual(digest, m["sha256"], f"Artifact checksum mismatch for {m['model_id']}")

    def test_security_secrets_gitignore_cors_and_privacy(self) -> None:
        # 1. Scan for exposed API keys or external telemetry trackers
        secret_patterns = [
            r"sk-[A-Za-z0-9]{16,}",
            r"AIza[0-9A-Za-z_-]{20,}",
            r"ghp_[A-Za-z0-9]{20,}",
            r"OPENAI_API_KEY",
            r"ANTHROPIC_API_KEY",
            r"GEMINI_API_KEY",
            r"sentry\.io",
            r"googletagmanager",
            r"segment\.com",
            r"mixpanel",
        ]
        for folder in ("backend", "frontend/src", "src", "paper"):
            for p in (ROOT / folder).rglob("*"):
                if not p.is_file() or p.suffix not in (".py", ".ts", ".tsx", ".js", ".mjs", ".json", ".tex", ".bib", ".md"):
                    continue
                txt = p.read_text(encoding="utf-8", errors="ignore")
                for pat in secret_patterns:
                    self.assertIsNone(re.search(pat, txt), f"Secret/telemetry match '{pat}' in {p}")

        # 2. Verify no paid external AI dependency in Python or Node manifests
        reqs = (
            (ROOT / "requirements-cardiolens.txt").read_text(encoding="utf-8")
            + "\n"
            + (ROOT / "backend" / "requirements-api.txt").read_text(encoding="utf-8")
            + "\n"
            + (ROOT / "frontend" / "package.json").read_text(encoding="utf-8")
        ).lower()
        for paid_sdk in ("openai", "anthropic", "google-generativeai", "cohere", "@sentry"):
            self.assertNotIn(paid_sdk, reqs)

        # 3. Verify .gitignore hygiene
        gi = (ROOT / ".gitignore").read_text(encoding="utf-8")
        for req_entry in (".venv/", ".env", "frontend/node_modules/", "frontend/.next/", "playwright-report/", "paper/*.aux"):
            self.assertIn(req_entry, gi)

        # 4. Verify backend request-limit, security headers, non-PII logging, and CORS guards
        cfg = get_settings()
        self.assertGreater(cfg.max_request_bytes, 1024)
        self.assertLessEqual(cfg.max_request_bytes, 1024 * 1024)
        self.assertNotIn("*", cfg.cors_origins)
        main_src = (ROOT / "backend" / "app" / "main.py").read_text(encoding="utf-8")
        self.assertIn("max_request_bytes", main_src)
        self.assertIn("X-Content-Type-Options", main_src)
        self.assertIn("X-Frame-Options", main_src)
        self.assertIn("Cache-Control", main_src)
        self.assertIn("allow_credentials=False", main_src)

        # 5. Verify row-level exclusion & figure traversal protection
        svc = ResearchDataService(cfg)
        with self.assertRaises(KeyError):
            svc.resolve_figure_path("benchmark_v2", "../../data/heart_cleveland.csv")
        with self.assertRaises(PermissionError):
            svc.resolve_download_artifact("out_of_fold_predictions")

    def test_frontend_routes_accessibility_reduced_motion_and_configs(self) -> None:
        fe = ROOT / "frontend"
        json.loads((fe / "package.json").read_text(encoding="utf-8"))
        tsconfig = json.loads((fe / "tsconfig.json").read_text(encoding="utf-8"))
        self.assertTrue(tsconfig["compilerOptions"]["strict"])

        routes = ["", "predict", "models", "compare", "research", "methodology", "about"]
        for r in routes:
            page = fe / "src" / "app" / r / "page.tsx"
            self.assertTrue(page.is_file(), f"Missing route: /{r}")

        pat = re.compile(r"from\s+[\"']@/([^\"']+)[\"']")
        for ts_file in (fe / "src").rglob("*.ts*"):
            txt = ts_file.read_text(encoding="utf-8")
            for imp in pat.findall(txt):
                ok = any(
                    (fe / "src" / imp).with_suffix(ext).is_file()
                    or (fe / "src" / imp / "index.ts").is_file()
                    or (fe / "src" / imp / "index.tsx").is_file()
                    for ext in ("", ".ts", ".tsx", ".css")
                )
                self.assertTrue(ok, f"Unresolved import '@/{imp}' in {ts_file}")

        # Reduced-motion & persistent disclaimer banner checks
        layout_txt = (fe / "src" / "app" / "layout.tsx").read_text(encoding="utf-8")
        self.assertIn("ResearchDisclaimerBanner", layout_txt)
        css_txt = (fe / "src" / "app" / "globals.css").read_text(encoding="utf-8")
        self.assertIn("prefers-reduced-motion", css_txt)
        hero_txt = (fe / "src" / "components" / "visuals" / "CardiacNetworkHero.tsx").read_text(encoding="utf-8")
        self.assertIn("useReducedMotion", hero_txt)

    def test_deployment_artifacts_exist_and_are_independent(self) -> None:
        be_docker = (ROOT / "backend" / "Dockerfile").read_text(encoding="utf-8")
        fe_docker = (ROOT / "frontend" / "Dockerfile").read_text(encoding="utf-8")
        compose = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
        self.assertIn("HEALTHCHECK", be_docker)
        self.assertIn("backend.app.main:app", be_docker)
        self.assertIn("HEALTHCHECK", fe_docker)
        self.assertIn("NEXT_PUBLIC_CARDIOLENS_API_URL", fe_docker)
        self.assertIn("backend:", compose)
        self.assertIn("frontend:", compose)
        self.assertTrue((ROOT / ".dockerignore").is_file())


if __name__ == "__main__":
    unittest.main()
