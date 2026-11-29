"""Verification suite for modular LaTeX manuscript, BibTeX keys, figures, and CSV table parity."""
from __future__ import annotations

import hashlib
import json
import re
import unittest
from pathlib import Path

import pandas as pd

from src.build_manuscript_tables import (
    build_ablation_table,
    build_calibration_table,
    build_cohorts_table,
    build_explainability_table,
    build_external_validation_table,
    build_internal_benchmark_table,
    build_simulated_mcar_table,
    build_subgroup_table,
)

ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = ROOT / "paper"
RESULTS_DIR = ROOT / "results"


class TestPaperSyncAndLaTeXLinter(unittest.TestCase):
    def _all_tex_files(self) -> list[Path]:
        return [PAPER_DIR / "main.tex", *sorted((PAPER_DIR / "sections").glob("*.tex"))]

    def test_generated_tables_match_builders_and_csvs(self) -> None:
        builders = {
            "tab_cohorts.tex": build_cohorts_table,
            "tab_internal_benchmark.tex": build_internal_benchmark_table,
            "tab_external_validation.tex": build_external_validation_table,
            "tab_feature_ablation.tex": build_ablation_table,
            "tab_simulated_mcar.tex": build_simulated_mcar_table,
            "tab_calibration.tex": build_calibration_table,
            "tab_subgroup_audit.tex": build_subgroup_table,
            "tab_explainability_stability.tex": build_explainability_table,
        }
        manifest = json.loads((PAPER_DIR / "tables_v2" / "generated_manifest.json").read_text(encoding="utf-8"))
        manifest_map = {item["file"]: item["sha256"] for item in manifest["tables"]}

        for fname, fn in builders.items():
            path = PAPER_DIR / "tables_v2" / fname
            self.assertTrue(path.is_file(), f"Missing generated table: {path}")
            on_disk = path.read_text(encoding="utf-8")
            rebuilt = fn().rstrip() + "\n"
            self.assertEqual(on_disk, rebuilt, f"Out-of-sync table detected: {fname}")
            self.assertEqual(hashlib.sha256(on_disk.encode("utf-8")).hexdigest(), manifest_map[fname])

        # Verify key serialized CSV numbers exist verbatim inside rendered tables
        bench_df = pd.read_csv(RESULTS_DIR / "benchmark_v2" / "model_comparison.csv")
        bench_tex = (PAPER_DIR / "tables_v2" / "tab_internal_benchmark.tex").read_text(encoding="utf-8")
        self.assertIn(f"{float(bench_df.iloc[0]['roc_auc_mean']):.4f}", bench_tex)
        self.assertIn(f"{float(bench_df.iloc[1]['brier_mean']):.4f}", bench_tex)

        ext_df = pd.read_csv(RESULTS_DIR / "cross_cohort_v2" / "external_validation.csv")
        hu_sv = ext_df[
            (ext_df["hospital"] == "Hungary")
            & (ext_df["model"] == "Soft Voting (Calibrated)")
            & (ext_df["data_mode"] == "zero_corrected_external")
        ].iloc[0]
        ext_tex = (PAPER_DIR / "tables_v2" / "tab_external_validation.tex").read_text(encoding="utf-8")
        self.assertIn(f"{float(hu_sv['roc_auc']):.4f}", ext_tex)
        self.assertIn(str(int(hu_sv["fn"])), ext_tex)

    def test_inputs_figures_citations_labels_and_syntax(self) -> None:
        bib_text = (PAPER_DIR / "references.bib").read_text(encoding="utf-8")
        bib_keys = set(re.findall(r"@\w+\{([^,\s]+),", bib_text))
        self.assertGreaterEqual(len(bib_keys), 15)

        fig_dirs = [
            PAPER_DIR / "figures",
            RESULTS_DIR / "benchmark_v2" / "figures",
            RESULTS_DIR / "cross_cohort_v2" / "figures",
            RESULTS_DIR / "explainability_v2" / "figures",
        ]

        all_text = ""
        for tex_path in self._all_tex_files():
            text = tex_path.read_text(encoding="utf-8")
            all_text += "\n" + text

            # Verify \input{...} targets exist
            for inc in re.findall(r"\\input\{([^}]+)\}", text):
                target = inc if inc.endswith(".tex") else f"{inc}.tex"
                self.assertTrue((PAPER_DIR / target).is_file(), f"Missing \\input target {target} referenced in {tex_path.name}")

            # Verify \includegraphics targets exist across graphicspath
            for img in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", text):
                found = any((d / img).is_file() for d in fig_dirs)
                self.assertTrue(found, f"Missing figure {img} referenced in {tex_path.name}")

            # Verify \cite{...} keys exist in references.bib
            for cite_grp in re.findall(r"\\cite[pt]?\{([^}]+)\}", text):
                for key in [k.strip() for k in cite_grp.split(",")]:
                    self.assertIn(key, bib_keys, f"Undefined BibTeX key '{key}' in {tex_path.name}")

            # Verify no unescaped '&' in narrative sections outside tabular tables or package options
            for lineno, line in enumerate(text.splitlines(), start=1):
                stripped = line.lstrip()
                if stripped.startswith("%") or stripped.startswith("\\usepackage"):
                    continue
                self.assertIsNone(
                    re.search(r"(?<!\\)&", line),
                    f"Unescaped '&' in narrative prose {tex_path.name}:{lineno}: {line}",
                )

            # Verify environment begin/end balance per file
            begins = re.findall(r"\\begin\{([^}]+)\}", text)
            ends = re.findall(r"\\end\{([^}]+)\}", text)
            self.assertEqual(sorted(begins), sorted(ends), f"Mismatched environments in {tex_path.name}")

        # Verify every \ref{...} resolves to a \label{...} across main + sections + tables_v2
        label_texts = all_text + "\n" + "\n".join(
            p.read_text(encoding="utf-8") for p in (PAPER_DIR / "tables_v2").glob("*.tex")
        )
        labels = set(re.findall(r"\\label\{([^}]+)\}", label_texts))
        refs = set(re.findall(r"\\ref\{([^}]+)\}", all_text))
        self.assertTrue(refs.issubset(labels), f"Undefined LaTeX \\ref labels: {refs - labels}")

    def test_matrices_and_all_21_sections_present(self) -> None:
        self.assertTrue((PAPER_DIR / "literature_comparison_matrix.md").is_file())
        self.assertTrue((PAPER_DIR / "research_evidence_matrix.md").is_file())
        sections_text = "\n".join(p.read_text(encoding="utf-8") for p in self._all_tex_files())
        required_headings = [
            "Abstract",
            "Keywords",
            "Introduction",
            "Related Work",
            "Research Questions and Contributions",
            "Dataset Description",
            "Data Preprocessing",
            "Proposed Methodology",
            "Experimental Design",
            "Evaluation Metrics",
            "Internal Validation Results",
            "External Validation Results",
            "Feature Ablation and Missingness Analysis",
            "Model Calibration",
            "Explainability Analysis",
            "Discussion",
            "Limitations",
            "Ethical Considerations",
            "Conclusion and Future Work",
            "Data and Code Availability",
        ]
        for h in required_headings:
            self.assertIn(f"\\section{{{h}}}", sections_text, f"Missing LaTeX section: {h}")
        self.assertIn(r"\renewcommand{\bibsection}{\section{References}}", (PAPER_DIR / "main.tex").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
