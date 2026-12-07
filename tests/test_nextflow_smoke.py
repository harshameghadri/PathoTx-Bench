#!/usr/bin/env python3
"""
Hygiene, schema, configuration, and live end-to-end `-profile test` + `-resume`
smoke tests for the PathoTx-Bench Nextflow DSL2 workflow.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from pathotx.config import load_benchmark_config
from pathotx.io.samplesheet import load_and_validate_samplesheet


def _collect_workflow_files() -> list[Path]:
    files = [
        REPO_ROOT / "main.nf",
        REPO_ROOT / "nextflow.config",
        REPO_ROOT / "docs" / "NEXTFLOW_QUICKSTART.md",
        REPO_ROOT / "examples" / "samplesheet_example.csv",
        REPO_ROOT / "examples" / "benchmark_config_example.yaml",
        Path(__file__).resolve(),
    ]
    files.extend(sorted((REPO_ROOT / "conf").glob("*.config")))
    files.extend(sorted((REPO_ROOT / "workflows").glob("*.nf")))
    files.extend(sorted((REPO_ROOT / "modules" / "local").glob("*.nf")))
    return files


class TestNextflowHygieneAndExamples:
    def test_no_forbidden_paths_or_word_in_workflow_files(self):
        forbidden_literals = (
            "/home/" + "harsha",
            "/mnt/" + "scratch",
            "/storage/" + "harsha_projects",
            "/Us" + "ers/",
            "sri" + "harsha",
        )
        forbidden_word_re = re.compile(r"\b" + "plat" + "form" + r"\b", re.IGNORECASE)

        workflow_files = _collect_workflow_files()
        assert len(workflow_files) >= 18
        for fpath in workflow_files:
            assert fpath.is_file(), f"Expected Nextflow deliverable missing: {fpath}"
            text = fpath.read_text(encoding="utf-8")
            lower = text.lower()
            for lit in forbidden_literals:
                assert lit not in lower, f"Forbidden literal {lit!r} found in {fpath}"
            assert not forbidden_word_re.search(text), f"Forbidden term found in {fpath}"

    def test_example_samplesheet_and_config_validate(self):
        cfg = load_benchmark_config(REPO_ROOT / "examples" / "benchmark_config_example.yaml")
        assert cfg.project_name == "PathoTx-Bench"
        assert cfg.qc.preset == "standard_he"
        assert cfg.panels.selected_organs == ["kidney", "lung", "breast"]

        df, report = load_and_validate_samplesheet(
            REPO_ROOT / "examples" / "samplesheet_example.csv",
            expr_matrix_path=cfg.expr_matrix,
            verify_files=False,
            require_expr=True,
        )
        assert report.n_rows == 6
        assert report.n_patients == 4
        assert report.has_paired_specimen_prep is True
        assert set(df["patient_id"]) == {"CPTAC-C3L-001", "CPTAC-C3N-002", "GTEX-1117F", "HOSP_0042"}

    @pytest.mark.parametrize("profile", ["local", "test", "docker", "singularity", "slurm"])
    def test_nextflow_profiles_resolve_cleanly(self, tmp_path, profile):
        nf_bin = shutil.which("nextflow")
        assert nf_bin is not None, "nextflow executable must be available on PATH"
        res = subprocess.run(
            [nf_bin, "config", str(REPO_ROOT / "main.nf"), "-profile", profile],
            cwd=str(tmp_path),
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"nextflow config -profile {profile} failed:\n{res.stderr}\n{res.stdout}"


class TestNextflowLiveSmokeAndResume:
    def test_profile_test_e2e_and_resume_with_zero_repo_clutter(self, tmp_path):
        nf_bin = shutil.which("nextflow")
        assert nf_bin is not None, "nextflow executable must be available on PATH"

        work_dir = tmp_path / "work"
        out_dir = tmp_path / "out"
        nf1_log = tmp_path / "nf1.log"
        nf2_log = tmp_path / "nf2.log"

        env = os.environ.copy()
        venv_bin = str(Path(sys.executable).resolve().parent)
        env["PATH"] = f"{venv_bin}:{env.get('PATH', '')}"

        # 1. Live end-to-end `-profile test` execution
        cmd1 = [
            nf_bin,
            "-log",
            str(nf1_log),
            "run",
            str(REPO_ROOT / "main.nf"),
            "-profile",
            "test",
            "-work-dir",
            str(work_dir),
            "--outdir",
            str(out_dir),
        ]
        res1 = subprocess.run(cmd1, cwd=str(tmp_path), env=env, capture_output=True, text=True, check=False)
        assert res1.returncode == 0, f"Nextflow run 1 failed:\nSTDOUT:\n{res1.stdout}\nSTDERR:\n{res1.stderr}"

        # Verify zero Nextflow clutter inside repository root
        assert not (REPO_ROOT / "work").exists(), "work/ must not be created inside repo"
        assert not list(REPO_ROOT.glob(".nextflow*")), ".nextflow* must not be created inside repo"

        # 2. Verify required output artifacts & schemas
        report_json = out_dir / "report" / "benchmark_report.json"
        audit_json = out_dir / "audit" / "audit_summary.json"
        bio_json = out_dir / "biology" / "biology_summary.json"
        subtype_json = out_dir / "subtypes" / "subtype_summary.json"

        for req_file in (
            report_json,
            out_dir / "report" / "benchmark_report.md",
            out_dir / "report" / "benchmark_report.html",
            audit_json,
            bio_json,
            subtype_json,
        ):
            assert req_file.is_file(), f"Missing expected Nextflow output: {req_file}"

        # Verify unified preds/ contains linear + all 3 test deep models without collisions
        expected_models = {
            "ridge_cv_tuned",
            "elastic_net_regression",
            "mean_predictor",
            "gated_attention_mil",
            "patch_gcn_network",
            "edge_aware_transformer",
        }
        preds_dir = out_dir / "preds"
        for m_name in expected_models:
            assert (preds_dir / f"{m_name}_gene_evaluations.csv").is_file()
            assert (preds_dir / f"{m_name}_test_predictions.npz").is_file()
        for deep_name in ("gated_attention_mil", "patch_gcn_network", "edge_aware_transformer"):
            assert (preds_dir / "checkpoints" / f"{deep_name}.pt").is_file()

        report_data = json.loads(report_json.read_text(encoding="utf-8"))
        assert report_data["project"] == "PathoTx-Bench"
        assert report_data["author"] == "Sri Harsha Meghadri"
        assert report_data["audit"] is not None
        assert report_data["biology"] is not None
        assert report_data["subtype"] is not None

        audit_data = json.loads(audit_json.read_text(encoding="utf-8"))
        assert expected_models.issubset(audit_data["model_summaries"].keys())
        assert audit_data["has_paired_specimen_prep"] is True
        assert "ffpe_to_frozen" in audit_data["cross_modality_audit"]
        assert "zeroshot" in audit_data["cross_modality_audit"]["ffpe_to_frozen"]
        assert "target_norm" in audit_data["cross_modality_audit"]["ffpe_to_frozen"]
        assert len(audit_data["ensemble_50_50_audit"]) >= 1

        bio_data = json.loads(bio_json.read_text(encoding="utf-8"))
        assert bio_data["n_domains"] == 6
        for dom_spec in bio_data["domains"].values():
            assert "composite_q_value" in dom_spec
            assert 0.0 <= float(dom_spec["composite_q_value"]) <= 1.0

        subtype_data = json.loads(subtype_json.read_text(encoding="utf-8"))
        assert set(subtype_data["classes"]) == {"SUBTYPE_IMMUNE", "SUBTYPE_PROLIF", "SUBTYPE_STROMA"}
        assert len(subtype_data["predicted_expression_ntp"]) >= 1

        # 3. Second invocation with `-resume` must cache tasks cleanly
        cmd2 = [
            nf_bin,
            "-log",
            str(nf2_log),
            "run",
            str(REPO_ROOT / "main.nf"),
            "-profile",
            "test",
            "-resume",
            "-work-dir",
            str(work_dir),
            "--outdir",
            str(out_dir),
        ]
        res2 = subprocess.run(cmd2, cwd=str(tmp_path), env=env, capture_output=True, text=True, check=False)
        assert res2.returncode == 0, f"Nextflow -resume failed:\nSTDOUT:\n{res2.stdout}\nSTDERR:\n{res2.stderr}"

        nf2_text = nf2_log.read_text(encoding="utf-8")
        assert ("Cached" in nf2_text) or ("stored" in nf2_text), f"Expected cached task hits in nf2.log:\n{nf2_text}"
        cached_hits = re.findall(r"Cached process > ", nf2_text)
        assert len(cached_hits) >= 10, f"Expected >=10 cached process hits on -resume, got {len(cached_hits)}"
        assert not (REPO_ROOT / "work").exists()
        assert not list(REPO_ROOT.glob(".nextflow*"))
