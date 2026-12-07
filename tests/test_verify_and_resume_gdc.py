#!/usr/bin/env python3
"""
Deterministic unit tests for scripts/verify_and_resume_gdc.py using authentic
GDC Data Portal TSV manifest schemas and real streaming MD5 digests.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import List

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import scripts.verify_and_resume_gdc as vrg  # noqa: E402
from scripts.verify_and_resume_gdc import (  # noqa: E402
    cleanup_failed_entries,
    compute_file_md5,
    load_gdc_manifest,
    main,
    run_verify_and_resume,
    verify_manifest_directory,
    verify_single_entry,
    write_filtered_manifest,
)


def _md5_bytes(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()


def _write_gdc_manifest(path: Path, rows: List[dict], fieldnames: List[str] | None = None) -> Path:
    cols = fieldnames or ["id", "filename", "md5", "size", "state"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=cols, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return path


def _make_authentic_entries() -> tuple[list[dict], dict[str, bytes]]:
    payloads = {
        "369058a0-4e50-43b3-b3e0-e2a7eafd5c76": b"gene_id\tgene_name\ttp_unstranded\nN_unmapped\t\t0\nENSG000001\tCD8A\t12.4\n",
        "18081e12-b7d5-43b4-ab26-7574b94b98f0": b"TIFF_BIG_SVS_HEADER_" + b"A" * 512,
        "320660cd-100a-4f5a-a604-4de3ced7f042": b"gene_id\tgene_name\ttp_unstranded\nENSG000002\tCOL1A1\t88.1\n",
        "b1bd4e23-6ce6-4608-bed7-314427a19a11": b"TIFF_BIG_SVS_HEADER_" + b"B" * 640,
    }
    filenames = {
        "369058a0-4e50-43b3-b3e0-e2a7eafd5c76": "70d623a4-5140-4010-8eed-5f95a9fdd168.rna_seq.augmented_star_gene_counts.tsv",
        "18081e12-b7d5-43b4-ab26-7574b94b98f0": "TCGA-05-4245-01A-01-BS1.41d3cf23-4e36-4e42-9e08-adfea139f37e.svs",
        "320660cd-100a-4f5a-a604-4de3ced7f042": "258b0b5e-2b09-4378-9606-83955ca19d7c.rna_seq.augmented_star_gene_counts.tsv",
        "b1bd4e23-6ce6-4608-bed7-314427a19a11": "TCGA-05-4249-01A-01-BS1.38c41760-cc43-4904-9575-803d1d92b992.svs",
    }
    rows = []
    for uid, data in payloads.items():
        rows.append(
            {
                "id": uid,
                "filename": filenames[uid],
                "md5": _md5_bytes(data),
                "size": str(len(data)),
                "state": "released",
            }
        )
    return rows, payloads


def test_load_gdc_manifest_valid_and_invalid(tmp_path: Path) -> None:
    rows, _ = _make_authentic_entries()
    rows[0]["md5"] = rows[0]["md5"].upper()
    valid_manifest = _write_gdc_manifest(tmp_path / "valid.txt", rows)
    parsed = load_gdc_manifest(valid_manifest)
    assert len(parsed) == 4
    assert parsed[0]["md5"] == rows[0]["md5"].lower()
    assert parsed[1]["filename"].endswith(".svs")

    # Missing required column
    bad_cols = _write_gdc_manifest(
        tmp_path / "missing_col.txt",
        [{"id": rows[0]["id"], "filename": rows[0]["filename"], "size": rows[0]["size"]}],
        fieldnames=["id", "filename", "size"],
    )
    with pytest.raises(ValueError, match="missing required columns"):
        load_gdc_manifest(bad_cols)

    # Invalid MD5 checksum
    bad_md5_rows = [dict(rows[0], md5="not_a_valid_md5_hash")]
    with pytest.raises(ValueError, match="32 hex chars"):
        load_gdc_manifest(_write_gdc_manifest(tmp_path / "bad_md5.txt", bad_md5_rows))

    # Path traversal in filename or id
    traversal_filename = [dict(rows[0], filename="../../etc/passwd")]
    with pytest.raises(ValueError, match="cannot contain '..'"):
        load_gdc_manifest(_write_gdc_manifest(tmp_path / "trav_fn.txt", traversal_filename))

    abs_id = [dict(rows[0], id="/tmp/escape")]
    with pytest.raises(ValueError, match="relative path"):
        load_gdc_manifest(_write_gdc_manifest(tmp_path / "abs_id.txt", abs_id))

    traversal_id = [dict(rows[0], id="../escape")]
    with pytest.raises(ValueError, match="cannot contain '..'"):
        load_gdc_manifest(_write_gdc_manifest(tmp_path / "trav_id.txt", traversal_id))

    dot_id = [dict(rows[0], id=".")]
    with pytest.raises(ValueError, match="invalid path segment"):
        load_gdc_manifest(_write_gdc_manifest(tmp_path / "dot_id.txt", dot_id))

    dot_filename = [dict(rows[0], filename="./foo.svs")]
    with pytest.raises(ValueError, match="invalid path segment"):
        load_gdc_manifest(_write_gdc_manifest(tmp_path / "dot_fn.txt", dot_filename))

    dup_rows = [rows[0], dict(rows[0])]
    with pytest.raises(ValueError, match="duplicate manifest id"):
        load_gdc_manifest(_write_gdc_manifest(tmp_path / "dup.txt", dup_rows))

    zero_size = [dict(rows[0], size="0")]
    with pytest.raises(ValueError, match="positive integer"):
        load_gdc_manifest(_write_gdc_manifest(tmp_path / "zero_sz.txt", zero_size))

    bad_size = [dict(rows[0], size="12_34")]
    with pytest.raises(ValueError, match="positive integer"):
        load_gdc_manifest(_write_gdc_manifest(tmp_path / "bad_sz.txt", bad_size))

    # Malformed short TSV row missing columns
    short_tsv = tmp_path / "short_row.txt"
    short_tsv.write_text("id\tfilename\tmd5\tsize\nonly_id\tfile.svs\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing required values"):
        load_gdc_manifest(short_tsv)

    # 4-column manifest omitting 'state' + UTF-8 BOM
    four_col_rows = [
        {k: row[k] for k in ("id", "filename", "md5", "size")}
        for row in rows
    ]
    bom_manifest = _write_gdc_manifest(
        tmp_path / "four_col_bom.txt",
        four_col_rows,
        fieldnames=["id", "filename", "md5", "size"],
    )
    bom_manifest.write_bytes(b"\xef\xbb\xbf" + bom_manifest.read_bytes())
    parsed_bom = load_gdc_manifest(bom_manifest)
    assert len(parsed_bom) == 4
    assert all(item["state"] == "released" for item in parsed_bom)

    # Empty manifest
    with pytest.raises(ValueError, match="zero entries"):
        load_gdc_manifest(_write_gdc_manifest(tmp_path / "empty.txt", []))


def test_verify_manifest_directory_classifies_all_states(tmp_path: Path) -> None:
    rows, payloads = _make_authentic_entries()
    dest_dir = tmp_path / "downloads"
    dest_dir.mkdir()

    # Entry 0: ok
    u0 = dest_dir / rows[0]["id"]
    u0.mkdir()
    (u0 / rows[0]["filename"]).write_bytes(payloads[rows[0]["id"]])
    assert compute_file_md5(u0 / rows[0]["filename"], chunk_size=16) == rows[0]["md5"]

    # Entry 1: missing with .partial file
    u1 = dest_dir / rows[1]["id"]
    u1.mkdir()
    partial_name = rows[1]["filename"] + ".partial"
    (u1 / partial_name).write_bytes(b"incomplete")

    # Entry 2: size_mismatch
    u2 = dest_dir / rows[2]["id"]
    u2.mkdir()
    (u2 / rows[2]["filename"]).write_bytes(b"short")

    # Entry 3: md5_mismatch (exact expected byte size, flipped last byte)
    u3 = dest_dir / rows[3]["id"]
    u3.mkdir()
    corrupt = bytearray(payloads[rows[3]["id"]])
    corrupt[-1] ^= 0xFF
    (u3 / rows[3]["filename"]).write_bytes(bytes(corrupt))

    audit = verify_manifest_directory(rows, dest_dir, check_md5=True, hash_workers=4)
    assert audit["total_files"] == 4
    assert audit["verified_files"] == 1
    assert audit["missing_files"] == 1
    assert audit["size_mismatch_files"] == 1
    assert audit["md5_mismatch_files"] == 1
    assert audit["verified_bytes"] == len(payloads[rows[0]["id"]])
    assert audit["remaining_bytes"] == audit["total_expected_bytes"] - audit["verified_bytes"]

    by_id = {rec["id"]: rec for rec in audit["results"]}
    assert by_id[rows[0]["id"]]["status"] == "ok"
    assert by_id[rows[1]["id"]]["status"] == "missing"
    assert by_id[rows[1]["id"]]["partial_files"] == [partial_name]
    assert by_id[rows[2]["id"]]["status"] == "size_mismatch"
    assert by_id[rows[3]["id"]]["status"] == "md5_mismatch"
    assert by_id[rows[3]["id"]]["actual_size"] == len(payloads[rows[3]["id"]])
    assert by_id[rows[3]["id"]]["actual_md5"] != rows[3]["md5"]


def test_write_filtered_manifest_preserves_schema(tmp_path: Path) -> None:
    rows, _ = _make_authentic_entries()
    failed_ids = {rows[1]["id"], rows[3]["id"]}
    out_manifest = tmp_path / "resume.tsv"
    written = write_filtered_manifest(rows, failed_ids, out_manifest)
    assert written == 2

    lines = out_manifest.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "id\tfilename\tmd5\tsize\tstate"
    assert len(lines) == 3
    reparsed = load_gdc_manifest(out_manifest)
    assert [r["id"] for r in reparsed] == [rows[1]["id"], rows[3]["id"]]
    assert reparsed[1]["filename"] == rows[3]["filename"]
    assert reparsed[1]["md5"] == rows[3]["md5"]
    assert reparsed[1]["size"] == rows[3]["size"]


def test_cleanup_failed_entries_safety(tmp_path: Path) -> None:
    rows, payloads = _make_authentic_entries()
    dest_dir = tmp_path / "downloads"
    dest_dir.mkdir()

    # Valid ok file (must NEVER be removed even if passed to cleanup_failed_entries)
    u0 = dest_dir / rows[0]["id"]
    u0.mkdir()
    ok_file = u0 / rows[0]["filename"]
    ok_file.write_bytes(payloads[rows[0]["id"]])

    # Missing file with .partial and logs/
    u1 = dest_dir / rows[1]["id"]
    u1.mkdir()
    partial_file = u1 / (rows[1]["filename"] + ".partial")
    partial_file.write_bytes(b"half")
    logs_dir = u1 / "logs"
    logs_dir.mkdir()
    (logs_dir / "gdc.log").write_text("retry log", encoding="utf-8")

    # Size-mismatch and MD5-mismatch final files
    u2 = dest_dir / rows[2]["id"]
    u2.mkdir()
    bad_size_file = u2 / rows[2]["filename"]
    bad_size_file.write_bytes(b"bad")

    u3 = dest_dir / rows[3]["id"]
    u3.mkdir()
    bad_md5_file = u3 / rows[3]["filename"]
    bad_md5_file.write_bytes(payloads[rows[3]["id"]][:-1] + b"X")

    records = [
        {"id": rows[0]["id"], "filename": rows[0]["filename"], "status": "ok"},
        {"id": rows[1]["id"], "filename": rows[1]["filename"], "status": "missing"},
        {"id": rows[2]["id"], "filename": rows[2]["filename"], "status": "size_mismatch"},
        {"id": rows[3]["id"], "filename": rows[3]["filename"], "status": "md5_mismatch"},
    ]

    # Pass 1 cleanup: keep partials & logs, delete corrupt final files, never touch ok_file
    removed_p1 = cleanup_failed_entries(records, dest_dir, remove_partials=False)
    assert ok_file.exists()
    assert not bad_size_file.exists()
    assert not bad_md5_file.exists()
    assert partial_file.exists()
    assert logs_dir.exists()
    assert len(removed_p1) == 2

    # Pass 2 cleanup: clear stuck partials & logs, still never touch ok_file
    removed_p2 = cleanup_failed_entries(records, dest_dir, remove_partials=True)
    assert ok_file.exists()
    assert not partial_file.exists()
    assert not logs_dir.exists()
    assert len(removed_p2) == 2


def test_symlink_and_traversal_guards_in_verify_and_cleanup(tmp_path: Path) -> None:
    rows, payloads = _make_authentic_entries()
    dest_dir = tmp_path / "downloads"
    dest_dir.mkdir()
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    secret_file = outside_dir / "keep_me.txt"
    secret_file.write_bytes(payloads[rows[0]["id"]])
    secret_logs = outside_dir / "outside_logs"
    secret_logs.mkdir()
    (secret_logs / "keep.log").write_text("keep", encoding="utf-8")

    # Symlinked uuid_dir escaping dest_dir must be treated as missing and never touched
    sym_uuid_dir = dest_dir / rows[0]["id"]
    sym_uuid_dir.symlink_to(outside_dir)
    res_sym_dir = verify_single_entry(rows[0], dest_dir, check_md5=True)
    assert res_sym_dir["status"] == "missing"
    assert res_sym_dir["partial_files"] == []

    # Symlinked target file inside real uuid_dir must also be treated as missing and un-deletable
    u1 = dest_dir / rows[1]["id"]
    u1.mkdir()
    sym_target = u1 / rows[1]["filename"]
    sym_target.symlink_to(secret_file)
    assert verify_single_entry(rows[1], dest_dir, check_md5=True)["status"] == "missing"

    # Symlinked logs directory and '.' / '../outside' records passed directly to cleanup
    dot_logs = dest_dir / "logs"
    dot_logs.mkdir()
    (dest_dir / "root.partial").write_bytes(b"keep-root")
    (u1 / "logs").symlink_to(secret_logs)

    removed = cleanup_failed_entries(
        [
            {"id": ".", "filename": rows[0]["filename"], "status": "missing"},
            {"id": "../outside", "filename": "keep_me.txt", "status": "md5_mismatch"},
            {"id": rows[0]["id"], "filename": "keep_me.txt", "status": "md5_mismatch"},
            {"id": rows[1]["id"], "filename": rows[1]["filename"], "status": "md5_mismatch"},
        ],
        dest_dir,
        remove_partials=True,
    )
    assert removed == []
    assert secret_file.exists()
    assert (secret_logs / "keep.log").exists()
    assert dot_logs.exists()
    assert (dest_dir / "root.partial").exists()
    assert sym_target.is_symlink()


def test_run_verify_and_resume_end_to_end_recovery(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rows, payloads = _make_authentic_entries()
    manifest_path = _write_gdc_manifest(tmp_path / "manifest.txt", rows)
    dest_dir = tmp_path / "raw"
    dest_dir.mkdir()

    # 2 valid files
    for idx in (0, 2):
        udir = dest_dir / rows[idx]["id"]
        udir.mkdir()
        (udir / rows[idx]["filename"]).write_bytes(payloads[rows[idx]["id"]])

    # 1 missing file with .partial
    u1 = dest_dir / rows[1]["id"]
    u1.mkdir()
    partial_u1 = u1 / (rows[1]["filename"] + ".partial")
    partial_u1.write_bytes(b"partial-chunk")

    # 1 MD5-corrupt file (same size, bad content)
    u3 = dest_dir / rows[3]["id"]
    u3.mkdir()
    corrupt_bytes = bytearray(payloads[rows[3]["id"]])
    corrupt_bytes[0] ^= 0x55
    corrupt_u3 = u3 / rows[3]["filename"]
    corrupt_u3.write_bytes(bytes(corrupt_bytes))

    observed_calls: list[dict] = []

    def fake_download_runner(cmd: list[str], cwd: Path) -> int:
        assert "--no-annotations" in cmd
        assert "--no-related-files" in cmd
        manifest_arg = Path(cmd[cmd.index("-m") + 1])
        resume_entries = load_gdc_manifest(manifest_arg)
        observed_calls.append(
            {
                "cmd": list(cmd),
                "cwd": cwd,
                "resume_ids": [r["id"] for r in resume_entries],
                "corrupt_removed_before_dl": not corrupt_u3.exists(),
                "partial_preserved_on_pass1": partial_u1.exists(),
            }
        )
        # Complete both missing/corrupted files cleanly
        for rec in resume_entries:
            out_dir = dest_dir / rec["id"]
            out_dir.mkdir(exist_ok=True)
            (out_dir / rec["filename"]).write_bytes(payloads[rec["id"]])
        partial_u1.unlink()
        return 0

    report = run_verify_and_resume(
        manifest_path=manifest_path,
        dest_dir=dest_dir,
        max_passes=3,
        hash_workers=4,
        backoff_seconds=0.0,
        download_runner=fake_download_runner,
    )

    assert len(observed_calls) == 1
    assert observed_calls[0]["resume_ids"] == [rows[1]["id"], rows[3]["id"]]
    assert observed_calls[0]["corrupt_removed_before_dl"] is True
    assert observed_calls[0]["partial_preserved_on_pass1"] is True
    assert not list(dest_dir.glob(".resume_manifest_pass*.tsv"))

    assert report["all_verified"] is True
    assert report["total_files"] == 4
    assert report["verified_files"] == 4
    assert report["remaining_bytes"] == 0
    assert report["passes_used"] == 1
    assert report["failed_entries"] == []

    saved_report = json.loads((dest_dir / "gdc_verification_report.json").read_text(encoding="utf-8"))
    assert saved_report["all_verified"] is True
    assert saved_report["verified_files"] == 4

    # Verify CLI main() exits 0 on verified directory without touching subprocess
    monkeypatch.setattr(vrg, "_default_download_runner", lambda *a, **k: pytest.fail("Should not download"))
    assert main(["--manifest", str(manifest_path), "--dest-dir", str(dest_dir)]) == 0


def test_run_verify_and_resume_clears_stuck_partial_on_pass2_and_fails_cleanly_if_unrecovered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows, payloads = _make_authentic_entries()
    manifest_path = _write_gdc_manifest(tmp_path / "manifest.txt", rows)
    dest_dir = tmp_path / "raw"
    dest_dir.mkdir()

    # Valid entries 0, 1, 2
    for idx in (0, 1, 2):
        udir = dest_dir / rows[idx]["id"]
        udir.mkdir()
        (udir / rows[idx]["filename"]).write_bytes(payloads[rows[idx]["id"]])

    # Entry 3 stuck with .partial + logs
    u3 = dest_dir / rows[3]["id"]
    u3.mkdir()
    stuck_partial = u3 / (rows[3]["filename"] + ".partial")
    stuck_partial.write_bytes(b"stuck-partial")
    (u3 / "logs").mkdir()
    (u3 / "logs" / "err.log").write_text("reset", encoding="utf-8")

    pass_states: list[dict] = []

    def failing_runner(cmd: list[str], cwd: Path) -> int:
        pass_num = len(pass_states) + 1
        pass_states.append(
            {
                "pass": pass_num,
                "partial_exists": stuck_partial.exists(),
                "logs_exists": (u3 / "logs").exists(),
            }
        )
        # Re-create corrupt/stuck state on pass 1 to force pass 2
        if pass_num == 2:
            stuck_partial.write_bytes(b"still-stuck")
        return 2  # non-zero gdc-client exit code

    report = run_verify_and_resume(
        manifest_path=manifest_path,
        dest_dir=dest_dir,
        max_passes=2,
        hash_workers=2,
        backoff_seconds=0.0,
        download_runner=failing_runner,
    )

    assert len(pass_states) == 2
    assert pass_states[0]["partial_exists"] is True
    assert pass_states[0]["logs_exists"] is True
    assert pass_states[1]["partial_exists"] is False
    assert pass_states[1]["logs_exists"] is False

    assert report["all_verified"] is False
    assert report["verified_files"] == 3
    assert report["passes_used"] == 2
    assert len(report["failed_entries"]) == 1
    assert report["failed_entries"][0]["id"] == rows[3]["id"]
    assert report["failed_entries"][0]["status"] == "missing"

    monkeypatch.setattr(vrg, "_default_download_runner", failing_runner)
    rc = main(
        [
            "--manifest",
            str(manifest_path),
            "--dest-dir",
            str(dest_dir),
            "--max-passes",
            "1",
        ]
    )
    assert rc == 1


def test_verify_only_never_downloads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rows, payloads = _make_authentic_entries()
    manifest_path = _write_gdc_manifest(tmp_path / "manifest.txt", rows)
    dest_dir = tmp_path / "raw"
    dest_dir.mkdir()

    # Only 3 of 4 present
    for idx in (0, 1, 2):
        udir = dest_dir / rows[idx]["id"]
        udir.mkdir()
        (udir / rows[idx]["filename"]).write_bytes(payloads[rows[idx]["id"]])

    def forbid_download(*args, **kwargs):
        raise AssertionError("Download must never be called with --verify-only")

    monkeypatch.setattr(vrg, "_default_download_runner", forbid_download)

    report = run_verify_and_resume(
        manifest_path=manifest_path,
        dest_dir=dest_dir,
        verify_only=True,
        download_runner=forbid_download,
    )
    assert report["all_verified"] is False
    assert report["passes_used"] == 0
    assert main(["--manifest", str(manifest_path), "--dest-dir", str(dest_dir), "--verify-only"]) == 1

    # Add 4th valid file -> exit 0
    u3 = dest_dir / rows[3]["id"]
    u3.mkdir()
    (u3 / rows[3]["filename"]).write_bytes(payloads[rows[3]["id"]])
    assert main(["--manifest", str(manifest_path), "--dest-dir", str(dest_dir), "--verify-only"]) == 0


def test_relative_paths_partial_pass1_narrowing_and_exception_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows, payloads = _make_authentic_entries()
    work_dir = tmp_path / "workspace"
    work_dir.mkdir()
    manifest_path = _write_gdc_manifest(work_dir / "m.tsv", rows)
    dest_dir = work_dir / "rel_raw"
    dest_dir.mkdir()
    fake_bin = work_dir / "bin" / "gdc-client"
    fake_bin.parent.mkdir()
    fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")

    # 2 valid initially (0, 1); 2 missing with partials + logs (2, 3)
    for idx in (0, 1):
        udir = dest_dir / rows[idx]["id"]
        udir.mkdir()
        (udir / rows[idx]["filename"]).write_bytes(payloads[rows[idx]["id"]])
    for idx in (2, 3):
        udir = dest_dir / rows[idx]["id"]
        udir.mkdir()
        (udir / (rows[idx]["filename"] + ".partial")).write_bytes(b"p")
        (udir / "logs").mkdir()
        (udir / "logs" / "p.log").write_text("x", encoding="utf-8")

    calls: list[dict] = []

    def cwd_enforcing_runner(cmd: list[str], cwd: Path) -> int:
        # Resolve relative-path bugs: cmd paths must remain valid when executed from cwd
        resolved_exe = (cwd / cmd[0]).resolve()
        resolved_manifest = (cwd / cmd[cmd.index("-m") + 1]).resolve()
        resolved_dest = (cwd / cmd[cmd.index("-d") + 1]).resolve()
        assert Path(cmd[0]).is_absolute() and resolved_exe == fake_bin.resolve()
        assert Path(cmd[cmd.index("-m") + 1]).is_absolute() and resolved_manifest.is_file()
        assert Path(cmd[cmd.index("-d") + 1]).is_absolute() and resolved_dest == dest_dir.resolve()
        assert cmd[cmd.index("-n") + 1] == "2"
        assert cmd[cmd.index("--retry-amount") + 1] == "10"
        assert cmd[cmd.index("--wait-time") + 1] == "10"

        resume_entries = load_gdc_manifest(resolved_manifest)
        resume_ids = [r["id"] for r in resume_entries]
        pass_num = len(calls) + 1
        calls.append({"pass": pass_num, "resume_ids": resume_ids, "cmd": list(cmd)})

        if pass_num == 1:
            # Complete only entry 2 and exit 2; entry 3 stays partial
            out2 = resolved_dest / rows[2]["id"]
            (out2 / (rows[2]["filename"] + ".partial")).unlink()
            (out2 / rows[2]["filename"]).write_bytes(payloads[rows[2]["id"]])
            return 2

        # Pass 2: entry 3's stuck .partial and logs must already be cleared before download
        out3 = resolved_dest / rows[3]["id"]
        assert not (out3 / (rows[3]["filename"] + ".partial")).exists()
        assert not (out3 / "logs").exists()
        (out3 / rows[3]["filename"]).write_bytes(payloads[rows[3]["id"]])
        return 0

    monkeypatch.chdir(work_dir)
    report = run_verify_and_resume(
        manifest_path=Path("m.tsv"),
        dest_dir=Path("rel_raw"),
        gdc_client="bin/gdc-client",
        n_processes=2,
        retry_amount=10,
        wait_time=10,
        max_passes=3,
        backoff_seconds=0.0,
        download_runner=cwd_enforcing_runner,
    )

    assert len(calls) == 2
    assert calls[0]["resume_ids"] == [rows[2]["id"], rows[3]["id"]]
    # Pass 2 must ONLY resume the single remaining file
    assert calls[1]["resume_ids"] == [rows[3]["id"]]
    assert report["all_verified"] is True
    assert report["passes_used"] == 2
    assert report["verified_files"] == 4
    assert Path(report["manifest"]) == manifest_path.resolve()
    assert Path(report["dest_dir"]) == dest_dir.resolve()

    # Verify temporary resume manifest is cleaned up even if download_runner raises
    (dest_dir / rows[3]["id"] / rows[3]["filename"]).unlink()

    def raising_runner(cmd: list[str], cwd: Path) -> int:
        raise RuntimeError("simulated network boom")

    with pytest.raises(RuntimeError, match="simulated network boom"):
        run_verify_and_resume(
            manifest_path=Path("m.tsv"),
            dest_dir=Path("rel_raw"),
            max_passes=1,
            backoff_seconds=0.0,
            download_runner=raising_runner,
        )
    assert not list(dest_dir.glob(".resume_manifest_pass*.tsv"))
