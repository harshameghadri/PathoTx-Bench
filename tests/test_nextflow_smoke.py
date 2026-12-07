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
        venv_bin = str(Path(sys.executable).parent)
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

    def test_relative_expr_dir_staging_and_schema_citation(self, tmp_path):
        import yaml
        import tifffile
        import numpy as np

        nf_bin = shutil.which("nextflow")
        assert nf_bin is not None, "nextflow executable must be available on PATH"

        # 1. Validate CITATION.cff and nextflow_schema.json
        cff_path = REPO_ROOT / "CITATION.cff"
        assert cff_path.is_file()
        cff = yaml.safe_load(cff_path.read_text(encoding="utf-8"))
        assert cff["cff-version"] == "1.2.0"
        assert cff["version"] == "1.0.0"
        assert cff["authors"][0]["email"] == "harsha@newgenia.com"
        assert "0000-0001-8765-5162" in cff["authors"][0]["orcid"]

        schema_path = REPO_ROOT / "nextflow_schema.json"
        assert schema_path.is_file()
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        props = {}
        for d in schema["definitions"].values():
            props.update(d["properties"])
        for req_param in ("samplesheet", "config", "outdir", "backbone", "models", "deep_models", "synthetic_demo"):
            assert req_param in props

        # 2. Verify Nextflow pipeline stages relative `expr/*.tsv` paths without colliding with PREPARE_EXPRESSION
        cohort_dir = tmp_path / "cohort"
        (cohort_dir / "slides").mkdir(parents=True)
        (cohort_dir / "expr").mkdir(parents=True)

        rng = np.random.default_rng(11)
        genes = [f"ENSG{i:05d}" for i in range(10)]
        names = [f"G{i}" for i in range(10)]
        rows = []
        for idx in range(6):
            pid = f"EXT-PT-{idx:03d}"
            sid = f"{pid}-S1"
            slide_rel = f"slides/{sid}.tif"
            expr_rel = f"expr/{pid}.tsv"
            img = np.full((256, 256, 3), 255, dtype=np.uint8)
            img[32:224, 32:224] = [205, 135, 175]
            img[32:224:4, 32:224:4] = [90, 40, 120]
            img[33:224:4, 33:224:4] = [90, 40, 120]
            tifffile.imwrite(cohort_dir / slide_rel, img)
            lines = [
                "gene_id\tgene_name\tgene_type\ttpm_unstranded",
                *[f"{g}\t{n}\tprotein_coding\t{rng.uniform(5.0, 50.0):.3f}" for g, n in zip(genes, names)],
            ]
            (cohort_dir / expr_rel).write_text("\n".join(lines) + "\n", encoding="utf-8")
            sp = "train" if idx < 4 else ("val" if idx == 4 else "test")
            rows.append(
                {
                    "patient_id": pid,
                    "sample_id": f"{pid}-01",
                    "slide_id": sid,
                    "slide_path": slide_rel,
                    "expr_path": expr_rel,
                    "cohort_id": "test_ext",
                    "tissue_type": "colon",
                    "specimen_prep": "ffpe",
                    "tissue_state": "primary_tumor",
                    "site_id": "H1" if idx % 2 == 0 else "H2",
                    "mpp": "0.5",
                    "split": sp,
                }
            )
        ss_path = cohort_dir / "samplesheet.csv"
        import pandas as pd
        pd.DataFrame(rows).to_csv(ss_path, index=False)

        cfg_path = cohort_dir / "config.yaml"
        cfg_path.write_text(
            "project_name: PathoTx-Bench\n"
            "extract:\n  backbone: synthetic\n  target_mpp: 0.5\n  tile_size: 32\n  step_size: 32\n  max_patches_per_slide: 4\n"
            "qc:\n  min_patches: 1\n  blur_laplacian_min: 10.0\n  tissue_threshold: 0.05\n"
            "expression:\n  n_top_genes: 10\n  force_include_genes: [G0, G1]\n"
            "train:\n  linear_models: [ridge_cv_tuned, mean_predictor]\n  deep_models: []\n",
            encoding="utf-8",
        )

        work_dir = tmp_path / "nf_work"
        out_dir = tmp_path / "nf_out"
        nf_res_cfg = tmp_path / "ci_resources.config"
        nf_res_cfg.write_text(
            "process {\n"
            "    withLabel: 'cpu_low|cpu_high|gpu_extract|gpu_train' {\n"
            "        cpus   = 1\n"
            "        memory = '2.GB'\n"
            "        time   = '10.m'\n"
            "    }\n"
            "}\n",
            encoding="utf-8",
        )
        env = os.environ.copy()
        venv_bin = str(Path(sys.executable).parent)
        env["PATH"] = f"{venv_bin}:{env.get('PATH', '')}"

        cmd = [
            nf_bin,
            "-log",
            str(tmp_path / "nf_expr.log"),
            "run",
            str(REPO_ROOT / "main.nf"),
            "-profile",
            "local",
            "-c",
            str(nf_res_cfg),
            "--samplesheet",
            str(ss_path),
            "--config",
            str(cfg_path),
            "--models",
            "none",
            "-work-dir",
            str(work_dir),
            "--outdir",
            str(out_dir),
        ]
        res = subprocess.run(cmd, cwd=str(tmp_path), env=env, capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"Nextflow relative expr/ run failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        assert (out_dir / "report" / "benchmark_report.json").is_file()
