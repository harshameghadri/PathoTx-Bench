#!/usr/bin/env python3
"""
Tests for repository hygiene, cohort splits, configs, packaging, containers, SLURM,
and pipeline validation/integrity scripts.
"""

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import scripts.validate_complete_pipeline as vcp
import scripts.verify_data_integrity as vdi


def _write_star_tsv(path: Path, n_genes: int = 8) -> None:
    """Write an authentic GENCODE v36 STAR gene counts TSV with comment and N_* header rows."""
    lines = [
        "# gene-model: GENCODE v36",
        "gene_id\tgene_name\tgene_type\tunstranded\tstranded_first\tstranded_second\ttpm_unstranded\tfpkm_unstranded\tfpkm_uq_unstranded",
        "N_unmapped\t\t\t1000\t1000\t1000\t\t\t",
        "N_multimapping\t\t\t2000\t2000\t2000\t\t\t",
        "N_noFeature\t\t\t500\t500\t500\t\t\t",
        "N_ambiguous\t\t\t300\t300\t300\t\t\t",
    ]
    for i in range(n_genes):
        tpm = 10.0 + i * 2.5
        lines.append(
            f"ENSG0000000000{i}.1\tGENE{i}\tprotein_coding\t{100 + i}\t{50 + i}\t{50 + i}\t{tpm:.4f}\t{tpm * 0.4:.4f}\t{tpm * 0.45:.4f}"
        )
    path.write_text("\n".join(lines) + "\n")


def _write_h5_bag(path: Path, n_patches: int = 12, fdim: int = 2048, coord_key: str = "coordinates") -> None:
    """Write a synthetic per-slide HDF5 feature bag matching the pipeline schema."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as hf:
        hf.create_dataset("features", data=np.random.randn(n_patches, fdim).astype(np.float32))
        hf.create_dataset(coord_key, data=np.random.randint(0, 10000, size=(n_patches, 2), dtype=np.int32))
        hf.attrs["slide_id"] = path.stem
        hf.attrs["feature_dim"] = fdim
        hf.attrs["n_patches"] = n_patches


def _build_synthetic_cohort_tree(base: Path, coord_key: str = "coordinates", use_slide_features_dir: bool = True, fdim: int = 2048) -> None:
    """Create a complete miniature cohort workspace in tmp_path."""
    (base / "data" / "mappings").mkdir(parents=True, exist_ok=True)
    (base / "data" / "expression").mkdir(parents=True, exist_ok=True)
    (base / "data" / "features").mkdir(parents=True, exist_ok=True)
    (base / "splits").mkdir(parents=True, exist_ok=True)
    (base / "manifests").mkdir(parents=True, exist_ok=True)

    rows = []
    splits = {
        "train": ["TCGA-AA-1001", "TCGA-AA-1002", "TCGA-AA-1003", "TCGA-AA-1004"],
        "val": ["TCGA-AA-2001"],
        "test": ["TCGA-AA-3001"],
    }

    for split_name, patients in splits.items():
        split_rows = []
        for idx, pt in enumerate(patients):
            wsi_fn = f"{pt}-01A-01-TS1.uuid-{idx}.svs"
            rna_fn = f"rna-{pt}-{idx}.rna_seq.augmented_star_gene_counts.tsv"
            slide_id = Path(wsi_fn).stem
            row = {
                "standard_barcode": pt,
                "slide_id": slide_id,
                "wsi_uuid": f"wsi-uuid-{pt}",
                "wsi_filename": wsi_fn,
                "patient_barcode": pt,
                "wsi_sample_barcode": f"{pt}-01A",
                "sample_type_wsi": "Primary Tumor",
                "rna_uuid": f"rna-uuid-{pt}",
                "rna_filename": rna_fn,
                "rna_sample_barcode": f"{pt}-01A",
                "sample_type_rna": "Primary Tumor",
            }
            rows.append(row)
            split_rows.append(row)

            _write_star_tsv(base / "data" / "expression" / rna_fn)
            h5_path = (
                base / "data" / "features" / "slide_features" / f"{slide_id}.h5"
                if use_slide_features_dir
                else base / "data" / "features" / f"{slide_id}.h5"
            )
            _write_h5_bag(h5_path, fdim=fdim, coord_key=coord_key)

        pd.DataFrame(split_rows).to_csv(base / "splits" / f"{split_name}_samples.csv", index=False)
        (base / "splits" / f"{split_name}_sample_ids.json").write_text(json.dumps(patients))

    pd.DataFrame(rows).to_csv(base / "data" / "mappings" / "paired_samples_full_cohort.csv", index=False)
    (base / "splits" / "split_info.json").write_text(json.dumps({"total_patients": 6, "no_synthetic_demo_ids": True}))

    cfg = {
        "project": {"name": "pathotx-bench", "root": "."},
        "expression": {"filter_top_genes": 1000},
        "features": {"backbone": "resnet50"},
        "training": {"model": {"fdim": 2048, "out_dim": 1000}},
        "logging": {"wandb": False},
    }
    (base / "config.yaml").write_text(yaml.safe_dump(cfg))


class TestConfigs:
    def test_config_yaml_alignment(self):
        cfg_text = (REPO_ROOT / "config.yaml").read_text()
        assert "/Users/" not in cfg_text
        cfg = yaml.safe_load(cfg_text)

        assert cfg["project"]["root"] == "."
        assert cfg["expression"]["filter_top_genes"] == 1000
        assert cfg["training"]["model"]["out_dim"] == 1000
        assert cfg["features"]["backbone"] == "resnet50"
        assert cfg["training"]["model"]["fdim"] == 2048
        assert cfg["logging"]["wandb"] is False

    def test_config_full_pipeline_yaml_alignment(self):
        cfg_text = (REPO_ROOT / "config_full_pipeline.yaml").read_text()
        assert "/Users/" not in cfg_text
        cfg = yaml.safe_load(cfg_text)

        assert cfg["project"]["root"] == "."
        assert cfg["expression"]["filter_top_genes"] in (1000, 5000)
        assert cfg["expression"]["filter_top_genes"] == cfg["training"]["model"]["out_dim"]
        assert cfg["features"]["backbone"] == "resnet50"
        assert cfg["training"]["model"]["fdim"] == 2048


class TestRealCohortSplits:
    def test_splits_regenerated_without_demo_ids(self):
        splits_dir = REPO_ROOT / "splits"
        demo_pattern = re.compile(r"TCGA-A6-00[0-4][0-9]")

        for file_path in splits_dir.iterdir():
            if file_path.is_file():
                content = file_path.read_text()
                assert not demo_pattern.search(content), f"Found synthetic demo ID in {file_path.name}"

        train_patients = json.loads((splits_dir / "train_patients.json").read_text())
        val_patients = json.loads((splits_dir / "val_patients.json").read_text())
        test_patients = json.loads((splits_dir / "test_patients.json").read_text())

        assert len(train_patients) == 320
        assert len(val_patients) == 68
        assert len(test_patients) == 70
        assert set(train_patients).isdisjoint(val_patients)
        assert set(train_patients).isdisjoint(test_patients)
        assert set(val_patients).isdisjoint(test_patients)

        for split_name, expected_patients in [
            ("train", train_patients),
            ("val", val_patients),
            ("test", test_patients),
        ]:
            sample_ids = json.loads((splits_dir / f"{split_name}_sample_ids.json").read_text())
            assert sample_ids == expected_patients

            df = pd.read_csv(splits_dir / f"{split_name}_samples.csv")
            assert not df.empty
            assert {"standard_barcode", "slide_id", "patient_barcode", "sample_type_wsi", "sample_type_rna", "wsi_filename", "rna_filename"}.issubset(df.columns)
            assert (df["sample_type_wsi"] == df["sample_type_rna"]).all()
            assert (df["standard_barcode"] == df["patient_barcode"]).all()
            expected_slide_ids = df["wsi_filename"].map(lambda x: Path(str(x)).stem)
            assert (df["slide_id"] == expected_slide_ids).all()
            assert set(df["patient_barcode"]) == set(expected_patients)

        split_info = json.loads((splits_dir / "split_info.json").read_text())
        assert split_info["total_patients"] == 458
        assert split_info["train_patients"] == 320
        assert split_info["val_patients"] == 68
        assert split_info["test_patients"] == 70
        assert split_info["total_samples"] == 990
        assert split_info["train_samples"] == 680
        assert split_info["val_samples"] == 159
        assert split_info["test_samples"] == 151
        assert split_info["no_synthetic_demo_ids"] is True


class TestStaleFilesDeleted:
    def test_duplicate_archive_and_marimo_removed(self):
        assert not (REPO_ROOT / "archive").exists()
        assert not (REPO_ROOT / "notebooks" / "marimo_app.py").exists()
        assert not (REPO_ROOT / "scripts" / "archive").exists()
        assert not (REPO_ROOT.parent / ".claude" / "settings.local.json").exists()
        assert not (REPO_ROOT / ".claude" / "settings.local.json").exists()
        if not (REPO_ROOT / ".git").exists():
            assert not (REPO_ROOT / ".github").exists()
        assert not (REPO_ROOT / "notebooks" / "__marimo__").exists()
        assert not (REPO_ROOT / "notebooks" / "06_Pathway_Enrichment_and_Spatial_Attention.html").exists()
        assert not (REPO_ROOT / "marimo_dashboard.html").exists()
        assert not (REPO_ROOT / "test_gdc_payload.json").exists()
        assert not (REPO_ROOT / "coad_mapping.csv").exists()
        assert not (REPO_ROOT / "data" / "mappings" / "tcga_coad_mapping_INVALID_ROUNDROBIN_BACKUP.csv").exists()


class TestPackagingContainersAndSlurm:
    def test_requirements_txt_updated(self):
        req_text = (REPO_ROOT / "requirements.txt").read_text()
        lines = [line.strip() for line in req_text.splitlines()]
        active_lines = [line for line in lines if line and not line.startswith("#")]

        assert "opencv-python-headless>=4.8.0" in active_lines
        assert not any(line.startswith("opencv-python>=") or line == "opencv-python" for line in active_lines)
        for dep in [
            "plotly>=5.15.0",
            "marimo>=0.10.0",
            "jinja2>=3.1.0",
            "kaleido>=0.2.1",
            "joblib>=1.3.0",
            "threadpoolctl>=3.1.0",
            "tifffile>=2023.4.12",
        ]:
            assert dep in active_lines
        assert not any(line.startswith("staintools") for line in active_lines)
        assert any("staintools" in line for line in lines if line.startswith("#"))

    def test_setup_py_updated(self):
        setup_text = (REPO_ROOT / "setup.py").read_text()
        assert 'name="pathotx-bench"' in setup_text
        assert 'author="Sri Harsha Meghadri"' in setup_text
        assert 'author_email="harsha@newgenia.com"' in setup_text
        assert 'python_requires=">=3.10"' in setup_text
        assert "py_modules=" in setup_text
        assert "yourusername" not in setup_text
        assert "staintools>=2.1.2" in setup_text
        for dep in [
            "opencv-python-headless>=4.8.0",
            "transformers>=4.40.0,<5.0.0",
            "plotly>=5.15.0",
            "marimo>=0.10.0",
            "jinja2>=3.1.0",
            "kaleido>=0.2.1",
            "joblib>=1.3.0",
            "threadpoolctl>=3.1.0",
            "tifffile>=2023.4.12",
        ]:
            assert dep in setup_text

    def test_environment_yml_updated(self):
        env_text = (REPO_ROOT / "environment.yml").read_text()
        assert "staintools>=2.1.2" in env_text
        for pkg in ("joblib", "threadpoolctl", "tifffile"):
            assert pkg in env_text

    def test_containers_include_blas_lapack_gfortran_pkgconfig(self):
        for filename in ("Dockerfile", "Singularity.def"):
            content = (REPO_ROOT / filename).read_text()
            for pkg in (
                "libblas-dev",
                "liblapack-dev",
                "gfortran",
                "pkg-config",
                "python-is-python3",
                "libgl1",
                "libglib2.0-0",
            ):
                assert pkg in content, f"Missing {pkg} in {filename}"
            assert "pip3 install" in content and "/workspace" in content

    def test_sbatch_captures_singularity_exit_code_before_echo(self):
        sbatch_path = REPO_ROOT / "run_train.sbatch"
        content = sbatch_path.read_text()

        assert "/path/to/histo-" + "gem.sif" not in content
        assert "PATHOTX_SIF" in content

        sing_idx = content.index("singularity exec")
        capture_idx = content.index("TRAIN_EXIT=$?")
        end_echo_idx = content.index('echo "End time: $(date)"')
        exit_echo_idx = content.index('echo "Job completed with exit code: $TRAIN_EXIT"')
        exit_cmd_idx = content.index("exit $TRAIN_EXIT")

        assert sing_idx < capture_idx < end_echo_idx < exit_echo_idx < exit_cmd_idx
        subprocess.run(["bash", "-n", str(sbatch_path)], check=True)

    def test_root_ci_workflow_exists_and_targets_valid_root(self):
        standalone_ci = REPO_ROOT / ".github" / "workflows" / "ci.yml"
        monorepo_ci = REPO_ROOT.parent / ".github" / "workflows" / "ci.yml"
        if standalone_ci.is_file():
            ci_path = standalone_ci
            is_standalone = True
        else:
            assert monorepo_ci.is_file(), "Root .github/workflows/ci.yml must exist"
            assert not standalone_ci.exists()
            ci_path = monorepo_ci
            is_standalone = False

        ci_text = ci_path.read_text(encoding="utf-8")
        ci_cfg = yaml.safe_load(ci_text)
        if not is_standalone:
            assert ci_cfg["defaults"]["run"]["working-directory"] == "histo-" + "gem"
        else:
            assert "working-directory" not in ci_cfg.get("defaults", {}).get("run", {})
        py_versions = [str(v) for v in ci_cfg["jobs"]["test"]["strategy"]["matrix"]["python-version"]]
        assert py_versions == ["3.10", "3.11", "3.12"]
        for tool in ("pytest", "pytest-cov", "flake8", "black", "mypy", "nextflow", "marimo"):
            assert tool in ci_text
        assert "pathotx" in ci_text


class TestNoPiiOrPrivatePaths:
    FORBIDDEN_PATTERNS = (
        re.compile("sri" + "harsha", re.IGNORECASE),
        re.compile("gmail" + r"\.com", re.IGNORECASE),
        re.compile("Investment_" + "Analysis"),
        re.compile("Google" + "Drive"),
        re.compile("/" + "Users/"),
        re.compile("/" + "home/" + "harsha"),
        re.compile("/" + "storage/" + "harsha"),
        re.compile("/" + "mnt/" + "scratch"),
        re.compile("your" + "username"),
    )
    SKIP_SUFFIXES = {
        ".png", ".jpg", ".jpeg", ".gif", ".pdf", ".svg", ".ico", ".webp",
        ".h5", ".hdf5", ".npy", ".npz", ".pt", ".pth", ".ckpt",
        ".svs", ".tif", ".tiff", ".ndpi", ".pyc", ".pyo", ".so",
        ".gz", ".zip", ".tar", ".log",
    }
    FALLBACK_SKIP_DIRS = {
        ".git", ".venv", "__pycache__", ".pytest_cache", "__marimo__",
        ".claude", "wsi", "expression", "features", "features_expanded",
        "tiles", "tiles_expanded", "checkpoints", "work", "logs",
    }

    @classmethod
    def _git_scan_root(cls) -> Path:
        return REPO_ROOT if (REPO_ROOT / ".git").exists() else REPO_ROOT.parent

    @classmethod
    def _collect_repo_text_files(cls) -> list[Path]:
        monorepo_root = cls._git_scan_root()
        this_file = Path(__file__).resolve()
        candidates: list[Path] = []

        if (monorepo_root / ".git").exists() and shutil.which("git"):
            proc = subprocess.run(
                ["git", "-C", str(monorepo_root), "ls-files", "-z", "-c", "-o", "--exclude-standard"],
                capture_output=True,
                check=True,
            )
            for rel_bytes in proc.stdout.split(b"\x00"):
                if not rel_bytes:
                    continue
                path = (monorepo_root / rel_bytes.decode("utf-8", errors="replace")).resolve()
                if path != this_file and path.is_file() and not path.is_symlink():
                    if path.suffix.lower() not in cls.SKIP_SUFFIXES:
                        candidates.append(path)
        else:
            for path in monorepo_root.rglob("*"):
                if any(part in cls.FALLBACK_SKIP_DIRS for part in path.parts):
                    continue
                if path.resolve() != this_file and path.is_file() and not path.is_symlink():
                    if path.suffix.lower() not in cls.SKIP_SUFFIXES:
                        candidates.append(path)
        return sorted(candidates)

    def test_no_pii_or_private_paths_in_repo_files(self):
        offenders: list[str] = []
        monorepo_root = self._git_scan_root()
        for file_path in self._collect_repo_text_files():
            text = file_path.read_text(encoding="utf-8", errors="ignore")
            for pattern in self.FORBIDDEN_PATTERNS:
                match = pattern.search(text)
                if match:
                    rel = file_path.relative_to(monorepo_root)
                    offenders.append(f"{rel}: matched {pattern.pattern!r} ({match.group(0)!r})")
                    break
        assert not offenders, "PII or private paths detected:\n" + "\n".join(offenders)

    def test_cms_stratification_summary_uses_relative_calls_csv(self):
        summary_path = (
            REPO_ROOT / "results" / "full_cohort_v3" / "cms_stratification" / "coad_cms_stratification_summary.json"
        )
        if summary_path.is_file():
            data = json.loads(summary_path.read_text(encoding="utf-8"))
            assert data["calls_csv"] == "results/full_cohort_v3/cms_stratification/coad_patient_molecular_calls.csv"


class TestValidationAndIntegrityScripts:
    def test_no_nonexistent_numpy_softmax(self):
        script_text = (REPO_ROOT / "scripts" / "validate_complete_pipeline.py").read_text()
        assert "np.random.softmax" not in script_text
        assert "softmax" in script_text

    def test_validate_complete_pipeline_e2e_ready_and_failed(self, tmp_path, monkeypatch):
        _build_synthetic_cohort_tree(tmp_path, coord_key="coordinates", use_slide_features_dir=True, fdim=2048)
        monkeypatch.chdir(tmp_path)

        assert vcp.main() == 0
        report = json.loads((tmp_path / "manifests" / "pipeline_validation_report.json").read_text())
        assert report["pipeline_status"] == "READY"
        assert all(report["validation_results"].values())

        # Any failed validation step must mark status FAILED
        fail_report = vcp.create_validation_report(
            {"Data Availability": True, "Mock Training": False},
            output_path=str(tmp_path / "manifests" / "fail_report.json"),
        )
        assert fail_report["pipeline_status"] == "FAILED"

        empty_report = vcp.create_validation_report(
            {},
            output_path=str(tmp_path / "manifests" / "empty_report.json"),
        )
        assert empty_report["pipeline_status"] == "FAILED"

    def test_validate_complete_pipeline_coords_fallback_and_failure_exit(self, tmp_path, monkeypatch):
        _build_synthetic_cohort_tree(tmp_path, coord_key="coords", use_slide_features_dir=False, fdim=2048)
        monkeypatch.chdir(tmp_path)

        assert vcp.main() == 0

        # Break availability and confirm main() returns non-zero and writes FAILED
        (tmp_path / "data" / "mappings" / "paired_samples_full_cohort.csv").unlink()
        assert vcp.main() == 1
        report = json.loads((tmp_path / "manifests" / "pipeline_validation_report.json").read_text())
        assert report["pipeline_status"] == "FAILED"

    def test_verify_data_integrity_e2e_and_config_mismatch(self, tmp_path, monkeypatch):
        _build_synthetic_cohort_tree(tmp_path, coord_key="coordinates", use_slide_features_dir=True, fdim=2048)
        monkeypatch.chdir(tmp_path)

        assert vdi.main() == 0
        summary = json.loads((tmp_path / "manifests" / "data_verification_summary.json").read_text())
        assert summary["pipeline_readiness"] is True
        assert summary["data_components"]["features"]["feature_dimension"] == 2048
        assert summary["data_components"]["expression"]["genes"] == 8

        # Mismatch config fdim -> must fail cleanly
        bad_cfg = {
            "project": {"name": "pathotx-bench", "root": "."},
            "expression": {"filter_top_genes": 1000},
            "training": {"model": {"fdim": 512, "out_dim": 1000}},
        }
        (tmp_path / "config.yaml").write_text(yaml.safe_dump(bad_cfg))
        assert vdi.verify_config_compatibility() is False
        assert vdi.main() == 1
        summary_bad = json.loads((tmp_path / "manifests" / "data_verification_summary.json").read_text())
        assert summary_bad["pipeline_readiness"] is False

    def test_verify_data_integrity_coords_fallback(self, tmp_path, monkeypatch):
        _build_synthetic_cohort_tree(tmp_path, coord_key="coords", use_slide_features_dir=False, fdim=2048)
        monkeypatch.chdir(tmp_path)
        assert vdi.verify_feature_files() is True

    @pytest.mark.skipif(
        not ((REPO_ROOT / "data" / "expression").is_dir() and (REPO_ROOT / "data" / "features").is_dir()),
        reason="Requires local untracked TCGA WSI/RNA dataset",
    )
    def test_real_cohort_readonly_checks(self, monkeypatch):
        monkeypatch.chdir(REPO_ROOT)
        assert vcp.validate_data_availability() is True
        assert vcp.validate_data_loading() is True
        assert vcp.validate_data_compatibility() is True
        assert vcp.validate_mock_training() is True

        assert vdi.verify_expression_data() is True
        assert vdi.verify_feature_files() is True
        assert vdi.verify_sample_pairing() is True
        assert vdi.verify_config_compatibility() is True


class TestBasicPipelineAuthenticGdcSchema:
    def test_test_basic_pipeline_uses_authentic_gdc_hits_schema(self):
        text = (REPO_ROOT / "tests" / "test_basic_pipeline.py").read_text()
        match = re.search(r"def test_download_tcga_api_call\(.*?\n(?=    def |\Z)", text, re.S)
        assert match is not None
        fn_body = match.group(0)
        assert "'hits':" in fn_body
        assert "'pagination':" in fn_body


class TestSlideModalityAuditMsIsFrozen:
    def test_compute_slide_modality_audit_counts_ms_as_frozen(self, tmp_path):
        import scripts.run_full_cohort_training as rfct

        specs = [
            "TCGA-AA-0001-01A-01-TS1.h5",
            "TCGA-AA-0002-01A-01-BS1.h5",
            "TCGA-AA-0003-01A-01-MS1.h5",
            "TCGA-AA-0004-01A-01-DX1.h5",
        ]
        recs = []
        for fn in specs:
            p = tmp_path / fn
            with h5py.File(p, "w") as hf:
                hf.create_dataset("features", data=np.zeros((2, 8), dtype=np.float32))
                hf.attrs["mpp_x"] = 0.25 if "MS" in fn else 0.50
                hf.attrs["objective_power"] = 40 if "MS" in fn else 20
            recs.append({"h5_paths": [str(p)], "slide_stems": [p.stem]})

        audit = rfct.compute_slide_modality_audit(recs)
        assert audit["counts"] == {"TS": 1, "BS": 1, "DX": 1, "MS": 1, "OTHER": 0}
        assert audit["frozen_slides_total"] == 3
        assert audit["ffpe_slides_total"] == 1
        assert audit["ms_is_frozen_middle_section"] is True
