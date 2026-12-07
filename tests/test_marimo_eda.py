#!/usr/bin/env python3
"""
Tests for PathoTx-Bench Marimo dashboard (`marimo_app.py`), EDA notebooks (`notebooks/eda/*.py`),
branding/path hygiene, `marimo check --strict`, and fresh-clone execution safety.
"""

from __future__ import annotations

import importlib.util
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent

MARIMO_PY_FILES = [
    REPO_ROOT / "marimo_app.py",
    REPO_ROOT / "notebooks" / "eda" / "01_cohort_hygiene_and_cms_eda.py",
    REPO_ROOT / "notebooks" / "eda" / "02_model_zoo_and_epoch_ablation_eda.py",
    REPO_ROOT / "notebooks" / "eda" / "03_multitissue_and_frozen_vs_ffpe_eda.py",
]

ALL_TARGET_DOCS = [
    *MARIMO_PY_FILES,
    REPO_ROOT / "notebooks" / "eda" / "README.md",
]

TRACKED_RESULT_SUBDIRS = [
    "results/full_cohort_v3",
    "results/epoch_ablation_v3",
    "results/phikon_vs_resnet50_benchmark_v2",
    "results/multitissue_v1",
    "splits",
    "manifests",
]

BINARY_SUFFIXES = {".npz", ".png", ".h5", ".hdf5", ".npy", ".pt", ".pth", ".ckpt", ".svs"}


def _cleanup_marimo_dirs() -> None:
    """Remove any temporary __marimo__ directories under REPO_ROOT."""
    for d in list(REPO_ROOT.rglob("__marimo__")):
        if ".venv" in d.parts:
            continue
        shutil.rmtree(d, ignore_errors=True)


@pytest.fixture(autouse=True)
def cleanup_marimo_after_test():
    yield
    _cleanup_marimo_dirs()


def _find_marimo_exe() -> str:
    cand = Path(sys.executable).parent / "marimo"
    if cand.is_file():
        return str(cand)
    which_exe = shutil.which("marimo")
    if which_exe:
        return which_exe
    pytest.fail("Could not locate marimo CLI executable in active Python environment.")
    return ""


def _load_app_module(py_path: Path, unique_tag: str) -> Any:
    mod_name = f"_test_marimo_{py_path.stem}_{unique_tag}"
    spec = importlib.util.spec_from_file_location(mod_name, py_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop(mod_name, None)
    return mod


def _render_text(obj: Any) -> str:
    return str(getattr(obj, "text", obj))


def _copy_tracked_receipts_only(dest_root: Path) -> None:
    """Simulate a fresh git clone containing ONLY tracked JSON/CSV/MD receipts (zero binaries)."""
    for rel_sub in TRACKED_RESULT_SUBDIRS:
        src_dir = REPO_ROOT / rel_sub
        if not src_dir.is_dir():
            continue
        for src_file in src_dir.rglob("*"):
            if not src_file.is_file():
                continue
            if src_file.suffix.lower() in BINARY_SUFFIXES:
                continue
            if src_file.suffix.lower() not in {".json", ".csv", ".md", ".txt"}:
                continue
            rel = src_file.relative_to(REPO_ROOT)
            out_file = dest_root / rel
            out_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_file, out_file)


class TestBrandingAndHygiene:
    def test_branding_and_zero_forbidden_strings(self):
        forbidden_tokens = [
            ("Histo" + "-GEM", re.IGNORECASE),
            ("TCGA-COAD" + "/READ", re.IGNORECASE),
            ("plat" + "form", re.IGNORECASE),
            ("Cohort " + "v2", re.IGNORECASE),
            ("/home/" + "harsha", 0),
            ("/mnt/" + "scratch", 0),
            ("/storage/" + "harsha_projects", 0),
            ("/Use" + "rs/", 0),
            ("sri" + "harsha", re.IGNORECASE),
            ("gmail" + r"\.com", re.IGNORECASE),
        ]

        for path in ALL_TARGET_DOCS:
            assert path.is_file(), f"Missing expected deliverable: {path}"
            text = path.read_text(encoding="utf-8")
            assert "PathoTx-Bench" in text, f"Missing PathoTx-Bench branding in {path}"
            assert "Sri Harsha Meghadri" in text, f"Missing author attribution in {path}"

            for pat_str, flags in forbidden_tokens:
                match = re.search(pat_str, text, flags)
                assert match is None, f"Forbidden pattern {pat_str!r} found in {path.name}: {match.group(0)!r}"


class TestMarimoStaticChecks:
    @pytest.mark.parametrize("app_path", MARIMO_PY_FILES, ids=[p.name for p in MARIMO_PY_FILES])
    def test_marimo_check_strict_exits_zero(self, app_path: Path):
        marimo_exe = _find_marimo_exe()
        proc = subprocess.run(
            [marimo_exe, "check", "--strict", str(app_path)],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, (
            f"marimo check --strict failed for {app_path.name}:\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )


class TestMarimoExecution:
    @pytest.mark.parametrize("app_path", MARIMO_PY_FILES, ids=[p.name for p in MARIMO_PY_FILES])
    def test_app_run_against_real_workspace(self, app_path: Path, monkeypatch):
        monkeypatch.chdir(REPO_ROOT)
        monkeypatch.setenv("PATHOTX_RESULTS_ROOT", str(REPO_ROOT))

        mod = _load_app_module(app_path, "real")
        outputs, defs = mod.app.run()

        non_null = [o for o in outputs if o is not None]
        assert len(non_null) >= 3, f"Expected >= 3 rendered cell outputs for {app_path.name}, got {len(non_null)}"
        combined = "\n".join(_render_text(o) for o in non_null)
        assert "PathoTx-Bench" in combined
        assert "Sri Harsha Meghadri" in combined
        assert "Traceback (most recent call last)" not in combined

        if app_path.name == "marimo_app.py":
            assert defs["MODEL_OPTIONS"], "MODEL_OPTIONS should be populated on real workspace"
            for tab_key in (
                "tab1_coad_view",
                "tab2_cms_view",
                "tab3_bio_view",
                "tab4_epoch_view",
                "tab5_phikon_view",
                "tab6_multitissue_view",
            ):
                tab_html = _render_text(defs[tab_key])
                assert len(tab_html) > 200, f"{tab_key} rendered unexpectedly short output"
            assert "composite_q_value" in _render_text(defs["tab3_bio_view"])
            assert "MPDU1" in _render_text(defs["tab3_bio_view"])
            assert "0.0533" in _render_text(defs["tab2_cms_view"])
            assert "curated_hallmark_subset" in _render_text(defs["tab3_bio_view"])

    @pytest.mark.parametrize("app_path", MARIMO_PY_FILES, ids=[p.name for p in MARIMO_PY_FILES])
    def test_app_run_fresh_clone_simulation_no_binaries(self, app_path: Path, tmp_path: Path, monkeypatch):
        clone_root = tmp_path / "fresh_clone"
        clone_root.mkdir(parents=True, exist_ok=True)
        _copy_tracked_receipts_only(clone_root)

        # Confirm zero binary files were copied into the fresh-clone simulation
        copied_binaries = [
            p for p in clone_root.rglob("*") if p.is_file() and p.suffix.lower() in BINARY_SUFFIXES
        ]
        assert copied_binaries == [], f"Unexpected binary files in fresh clone test: {copied_binaries}"

        monkeypatch.chdir(clone_root)
        monkeypatch.setenv("PATHOTX_RESULTS_ROOT", str(clone_root))

        mod = _load_app_module(app_path, "fresh_clone")
        outputs, defs = mod.app.run()

        non_null = [o for o in outputs if o is not None]
        assert len(non_null) >= 3
        assert "Traceback (most recent call last)" not in "\n".join(_render_text(o) for o in non_null)

        if app_path.name == "marimo_app.py":
            assert defs["TEST_PREDS_DATA"] == {}
            t1_text = _render_text(defs["tab1_coad_view"])
            assert "Fresh-clone mode" in t1_text
            for tab_key in (
                "tab1_coad_view",
                "tab2_cms_view",
                "tab3_bio_view",
                "tab4_epoch_view",
                "tab5_phikon_view",
                "tab6_multitissue_view",
            ):
                assert len(_render_text(defs[tab_key])) > 200
        elif app_path.name == "01_cohort_hygiene_and_cms_eda.py":
            assert len(_render_text(defs["splits_view"])) > 200
            assert len(_render_text(defs["audits_view"])) > 200
            assert "0.0533" in _render_text(defs["cms_view"])
        elif app_path.name == "02_model_zoo_and_epoch_ablation_eda.py":
            assert defs["HAS_TEST_NPZ"] is False
            assert "Fresh-clone notice" in _render_text(defs["gene_table_view"])
            assert len(_render_text(defs["epoch_view"])) > 200
            assert len(_render_text(defs["phikon_view"])) > 200
        elif app_path.name == "03_multitissue_and_frozen_vs_ffpe_eda.py":
            assert len(_render_text(defs["matrix_view"])) > 200
            assert len(_render_text(defs["transfer_ens_view"])) > 200
            bio_text = _render_text(defs["bio_mt_view"])
            assert "MPDU1" in bio_text
            assert "curated_hallmark_subset" in bio_text

    @pytest.mark.parametrize("app_path", MARIMO_PY_FILES, ids=[p.name for p in MARIMO_PY_FILES])
    def test_app_run_empty_directory_degrades_gracefully(self, app_path: Path, tmp_path: Path, monkeypatch):
        empty_root = tmp_path / "empty_workspace"
        empty_root.mkdir(parents=True, exist_ok=True)
        monkeypatch.chdir(empty_root)
        monkeypatch.setenv("PATHOTX_RESULTS_ROOT", str(empty_root))

        mod = _load_app_module(app_path, "empty")
        outputs, _ = mod.app.run()

        non_null = [o for o in outputs if o is not None]
        assert len(non_null) >= 2
        combined = "\n".join(_render_text(o) for o in non_null)
        assert "Traceback (most recent call last)" not in combined

    def test_marimo_app_tab_switching_via_defs(self, monkeypatch):
        monkeypatch.chdir(REPO_ROOT)
        monkeypatch.setenv("PATHOTX_RESULTS_ROOT", str(REPO_ROOT))
        mod = _load_app_module(REPO_ROOT / "marimo_app.py", "tabs")

        class _MockTab:
            def __init__(self, val: str):
                self.value = val

        outputs, defs = mod.app.run(defs={"nav_tabs": _MockTab("6. Multi-Tissue (LUAD & BRCA)")})
        assert any(o is not None for o in outputs)
        active_html = _render_text(defs["active_tab_view"])
        assert "TCGA-LUAD" in active_html
