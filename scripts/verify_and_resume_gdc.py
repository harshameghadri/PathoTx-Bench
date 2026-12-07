#!/usr/bin/env python3
"""
Cryptographic MD5 verification and resume downloader for GDC Data Portal manifests.

Audits all manifest entries by exact byte size and full streaming MD5 checksum,
generates a minimal filtered manifest for only missing or corrupted files, and
invokes gdc-client to resume those entries without re-downloading verified files.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import re
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Callable

REQUIRED_MANIFEST_COLUMNS = ("id", "filename", "md5", "size")
EXPORT_MANIFEST_COLUMNS = ("id", "filename", "md5", "size", "state")
MD5_PATTERN = re.compile(r"^[0-9a-fA-F]{32}$")
INT_PATTERN = re.compile(r"^[0-9]+$")


def setup_logging() -> logging.Logger:
    """Configure a concise logger for GDC verification and resume runs."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - [%(levelname)s] - %(message)s",
    )
    return logging.getLogger("PathoTx-GDCVerify")


LOGGER = setup_logging()


def _validate_relative_component(value: str, field_name: str, row_num: int) -> str:
    """Reject empty values, absolute paths, NUL bytes, and '..' traversal segments."""
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"Row {row_num}: '{field_name}' must be non-empty.")
    if "\x00" in cleaned:
        raise ValueError(f"Row {row_num}: '{field_name}' contains NUL byte.")
    if (
        cleaned.startswith(("/", "\\"))
        or Path(cleaned).is_absolute()
        or PurePosixPath(cleaned).is_absolute()
        or PureWindowsPath(cleaned).is_absolute()
    ):
        raise ValueError(f"Row {row_num}: '{field_name}' must be a relative path: {cleaned!r}")
    parts = cleaned.replace("\\", "/").split("/")
    if ".." in parts:
        raise ValueError(f"Row {row_num}: '{field_name}' cannot contain '..': {cleaned!r}")
    if "." in parts or "" in parts:
        raise ValueError(f"Row {row_num}: '{field_name}' contains invalid path segment: {cleaned!r}")
    if field_name == "id" and ("/" in cleaned or "\\" in cleaned):
        raise ValueError(f"Row {row_num}: 'id' cannot contain path separators: {cleaned!r}")
    return cleaned


def load_gdc_manifest(manifest_path: Path) -> list[dict[str, str]]:
    """Parse and validate a GDC TSV manifest file."""
    path = Path(manifest_path)
    if not path.is_file():
        raise FileNotFoundError(f"Manifest not found: {path}")

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if reader.fieldnames is None:
            raise ValueError(f"Manifest is empty or missing header: {path}")
        missing_cols = [col for col in REQUIRED_MANIFEST_COLUMNS if col not in reader.fieldnames]
        if missing_cols:
            raise ValueError(f"Manifest {path} missing required columns: {missing_cols}")

        entries: list[dict[str, str]] = []
        seen_ids: set[str] = set()
        for row_num, row in enumerate(reader, start=2):
            if any(row.get(col) is None for col in REQUIRED_MANIFEST_COLUMNS):
                raise ValueError(f"Row {row_num}: malformed TSV row missing required values.")

            entry_id = _validate_relative_component(str(row["id"]), "id", row_num)
            if entry_id in seen_ids:
                raise ValueError(f"Row {row_num}: duplicate manifest id {entry_id!r}.")
            seen_ids.add(entry_id)

            filename = _validate_relative_component(str(row["filename"]), "filename", row_num)

            raw_size = str(row["size"]).strip()
            if not INT_PATTERN.fullmatch(raw_size) or int(raw_size) <= 0:
                raise ValueError(f"Row {row_num}: 'size' must be a positive integer, got {raw_size!r}.")

            raw_md5 = str(row["md5"]).strip()
            if not MD5_PATTERN.fullmatch(raw_md5):
                raise ValueError(f"Row {row_num}: 'md5' must be 32 hex chars, got {raw_md5!r}.")

            state = str(row.get("state") or "released").strip() or "released"
            entries.append(
                {
                    "id": entry_id,
                    "filename": filename,
                    "md5": raw_md5.lower(),
                    "size": raw_size,
                    "state": state,
                }
            )

    if not entries:
        raise ValueError(f"Manifest contains zero entries: {path}")
    return entries


def compute_file_md5(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute lowercase hexadecimal MD5 digest via fixed-size streaming reads."""
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    digest = hashlib.md5()
    with Path(file_path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _is_safe_uuid_dir(uuid_dir: Path, dest_root: Path) -> bool:
    """Return True iff uuid_dir is a real subdirectory strictly inside dest_root."""
    if not uuid_dir.is_dir() or uuid_dir.is_symlink():
        return False
    resolved = uuid_dir.resolve()
    return resolved != dest_root and resolved.is_relative_to(dest_root)


def _is_safe_target_file(target: Path, dest_root: Path) -> bool:
    """Return True iff target is a regular non-symlink file strictly inside dest_root."""
    if not target.is_file() or target.is_symlink():
        return False
    resolved = target.resolve()
    return resolved != dest_root and resolved.is_relative_to(dest_root)


def verify_single_entry(
    entry: dict[str, str],
    dest_dir: Path,
    check_md5: bool = True,
) -> dict[str, Any]:
    """Verify byte size and optional MD5 checksum for a single GDC manifest entry."""
    dest_root = Path(dest_dir).resolve()
    uuid_dir = Path(dest_dir) / entry["id"]
    target = uuid_dir / entry["filename"]
    expected_size = int(entry["size"])
    expected_md5 = entry["md5"].lower()

    safe_dir = _is_safe_uuid_dir(uuid_dir, dest_root)
    partial_files: list[str] = []
    if safe_dir:
        partial_files = sorted(
            p.name for p in uuid_dir.glob("*.partial*") if _is_safe_target_file(p, dest_root)
        )

    actual_size: int | None = None
    actual_md5: str | None = None

    if not safe_dir or not _is_safe_target_file(target, dest_root):
        status = "missing"
    else:
        actual_size = target.stat().st_size
        if actual_size != expected_size:
            status = "size_mismatch"
        elif check_md5:
            actual_md5 = compute_file_md5(target)
            status = "ok" if actual_md5 == expected_md5 else "md5_mismatch"
        else:
            status = "ok"

    return {
        "id": entry["id"],
        "filename": entry["filename"],
        "status": status,
        "expected_size": expected_size,
        "actual_size": actual_size,
        "expected_md5": expected_md5,
        "actual_md5": actual_md5,
        "partial_files": partial_files,
    }


def verify_manifest_directory(
    entries: list[dict[str, str]],
    dest_dir: Path,
    check_md5: bool = True,
    hash_workers: int = 8,
) -> dict[str, Any]:
    """Audit all manifest entries in parallel and return aggregated counts and records."""
    workers = max(1, int(hash_workers))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(
            pool.map(lambda entry: verify_single_entry(entry, dest_dir, check_md5=check_md5), entries)
        )

    verified_files = sum(1 for r in results if r["status"] == "ok")
    missing_files = sum(1 for r in results if r["status"] == "missing")
    size_mismatch_files = sum(1 for r in results if r["status"] == "size_mismatch")
    md5_mismatch_files = sum(1 for r in results if r["status"] == "md5_mismatch")
    total_expected_bytes = sum(int(r["expected_size"]) for r in results)
    verified_bytes = sum(int(r["expected_size"]) for r in results if r["status"] == "ok")
    failed_entries = [r for r in results if r["status"] != "ok"]

    return {
        "total_files": len(results),
        "verified_files": verified_files,
        "missing_files": missing_files,
        "size_mismatch_files": size_mismatch_files,
        "md5_mismatch_files": md5_mismatch_files,
        "total_expected_bytes": total_expected_bytes,
        "verified_bytes": verified_bytes,
        "remaining_bytes": total_expected_bytes - verified_bytes,
        "results": results,
        "failed_entries": failed_entries,
    }


def _safe_unlink(path: Path, dest_root: Path, removed: list[str]) -> None:
    """Unlink a regular file only if it resolves strictly inside dest_root."""
    if not _is_safe_target_file(path, dest_root):
        return
    path.unlink()
    removed.append(str(path))


def _safe_rmtree(path: Path, dest_root: Path, removed: list[str]) -> None:
    """Remove a directory tree only if it resolves strictly inside dest_root."""
    if not _is_safe_uuid_dir(path, dest_root):
        return
    shutil.rmtree(path)
    removed.append(str(path))


def cleanup_failed_entries(
    failed_entries: list[dict[str, Any]],
    dest_dir: Path,
    remove_partials: bool = False,
) -> list[str]:
    """Delete corrupted final files (never 'ok' files) and optionally clear stuck partials."""
    dest_root = Path(dest_dir).resolve()
    removed: list[str] = []

    for record in failed_entries:
        status = record.get("status")
        if status == "ok":
            continue
        uuid_dir = Path(dest_dir) / str(record["id"])
        if not _is_safe_uuid_dir(uuid_dir, dest_root):
            continue
        target = uuid_dir / str(record["filename"])

        if status in {"size_mismatch", "md5_mismatch"}:
            _safe_unlink(target, dest_root, removed)

        if remove_partials:
            for partial in sorted(uuid_dir.glob("*.partial*")):
                _safe_unlink(partial, dest_root, removed)
            _safe_rmtree(uuid_dir / "logs", dest_root, removed)

    return removed


def write_filtered_manifest(
    entries: list[dict[str, str]],
    failed_ids: set[str],
    out_path: Path,
) -> int:
    """Write a GDC TSV manifest containing only entries whose UUID is in failed_ids."""
    filtered = [row for row in entries if row["id"] in failed_ids]
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with out_file.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(EXPORT_MANIFEST_COLUMNS),
            delimiter="\t",
            lineterminator="\n",
        )
        writer.writeheader()
        for row in filtered:
            writer.writerow(
                {
                    "id": row["id"],
                    "filename": row["filename"],
                    "md5": row["md5"],
                    "size": row["size"],
                    "state": row.get("state", "released") or "released",
                }
            )
    return len(filtered)


def _default_download_runner(cmd: list[str], cwd: Path) -> int:
    """Execute gdc-client subprocess and return its exit code without raising."""
    completed = subprocess.run(cmd, cwd=cwd, check=False)
    return int(completed.returncode)


def _build_report(
    manifest_path: Path,
    dest_dir: Path,
    entries: list[dict[str, str]],
    verified_map: dict[str, dict[str, Any]],
    failed_entries: list[dict[str, Any]],
    passes_used: int,
) -> dict[str, Any]:
    """Construct the final serializable verification report dictionary."""
    total_expected_bytes = sum(int(e["size"]) for e in entries)
    verified_bytes = sum(int(verified_map[e["id"]]["expected_size"]) for e in entries if e["id"] in verified_map)
    return {
        "manifest": str(manifest_path),
        "dest_dir": str(dest_dir),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "total_files": len(entries),
        "verified_files": len(verified_map),
        "all_verified": len(verified_map) == len(entries) and len(failed_entries) == 0,
        "total_expected_bytes": total_expected_bytes,
        "verified_bytes": verified_bytes,
        "remaining_bytes": total_expected_bytes - verified_bytes,
        "passes_used": passes_used,
        "failed_entries": failed_entries,
    }


def _log_audit_summary(prefix: str, audit: dict[str, Any]) -> None:
    """Emit concise verification status log line."""
    LOGGER.info(
        "%s: verified=%d/%d | missing=%d | size_mismatch=%d | md5_mismatch=%d | remaining=%.2f GB",
        prefix,
        audit["verified_files"],
        audit["total_files"],
        audit["missing_files"],
        audit["size_mismatch_files"],
        audit["md5_mismatch_files"],
        audit["remaining_bytes"] / 1e9,
    )


def _default_gdc_client() -> str:
    """Resolve gdc-client from PATH without hardcoded machine-specific paths."""
    return shutil.which("gdc-client") or "gdc-client"


def run_verify_and_resume(
    manifest_path: Path,
    dest_dir: Path,
    gdc_client: str | None = None,
    n_processes: int = 2,
    retry_amount: int = 10,
    wait_time: int = 10,
    max_passes: int = 3,
    hash_workers: int = 8,
    verify_only: bool = False,
    report_out: Path | None = None,
    backoff_seconds: float = 15.0,
    download_runner: Callable[[list[str], Path], int] | None = None,
) -> dict[str, Any]:
    """Audit a GDC download directory by MD5, resume missing/corrupt files, and write a JSON report."""
    manifest_file = Path(manifest_path).resolve()
    target_dir = Path(dest_dir).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    gdc_bin = gdc_client or _default_gdc_client()
    resolved_gdc_client = (
        str(Path(gdc_bin).resolve())
        if ("/" in str(gdc_bin) or "\\" in str(gdc_bin))
        else str(gdc_bin)
    )
    runner = download_runner or _default_download_runner

    entries = load_gdc_manifest(manifest_file)

    audit = verify_manifest_directory(entries, target_dir, check_md5=True, hash_workers=hash_workers)
    _log_audit_summary("Initial MD5 audit", audit)

    verified_map: dict[str, dict[str, Any]] = {
        rec["id"]: rec for rec in audit["results"] if rec["status"] == "ok"
    }
    failed_entries: list[dict[str, Any]] = list(audit["failed_entries"])
    passes_used = 0
    effective_max_passes = max(1, int(max_passes))

    if failed_entries and not verify_only:
        for pass_idx in range(1, effective_max_passes + 1):
            passes_used = pass_idx
            remove_partials = pass_idx >= 2
            removed = cleanup_failed_entries(failed_entries, target_dir, remove_partials=remove_partials)
            if removed:
                LOGGER.info("Pass %d cleanup removed %d stale/corrupted paths.", pass_idx, len(removed))

            failed_ids = {rec["id"] for rec in failed_entries}
            resume_manifest = target_dir / f".resume_manifest_pass{pass_idx}.tsv"
            try:
                written = write_filtered_manifest(entries, failed_ids, resume_manifest)
                LOGGER.info(
                    "Pass %d/%d: resuming %d file(s) via gdc-client.",
                    pass_idx,
                    effective_max_passes,
                    written,
                )
                cmd = [
                    resolved_gdc_client,
                    "download",
                    "-m",
                    str(resume_manifest),
                    "-d",
                    str(target_dir),
                    "-n",
                    str(n_processes),
                    "--retry-amount",
                    str(retry_amount),
                    "--wait-time",
                    str(wait_time),
                    "--no-annotations",
                    "--no-related-files",
                ]
                returncode = runner(cmd, target_dir)
                LOGGER.info("Pass %d gdc-client exited with code %d.", pass_idx, returncode)
            finally:
                if resume_manifest.exists():
                    resume_manifest.unlink()

            remaining_entries = [e for e in entries if e["id"] in failed_ids]
            recheck = verify_manifest_directory(
                remaining_entries,
                target_dir,
                check_md5=True,
                hash_workers=hash_workers,
            )
            for rec in recheck["results"]:
                if rec["status"] == "ok":
                    verified_map[rec["id"]] = rec
            failed_entries = list(recheck["failed_entries"])
            LOGGER.info(
                "Post-pass %d check: %d/%d total verified, %d remaining.",
                pass_idx,
                len(verified_map),
                len(entries),
                len(failed_entries),
            )
            if not failed_entries:
                break
            if pass_idx < effective_max_passes and backoff_seconds > 0:
                time.sleep(backoff_seconds * pass_idx)

    # Sanity stat check on previously verified files so final report reflects current disk state.
    if verified_map:
        verified_entries = [e for e in entries if e["id"] in verified_map]
        stat_check = verify_manifest_directory(
            verified_entries,
            target_dir,
            check_md5=False,
            hash_workers=hash_workers,
        )
        for bad in stat_check["failed_entries"]:
            verified_map.pop(bad["id"], None)
            failed_entries.append(bad)

    # Deduplicate failed_entries in manifest order in case stat check appended any.
    failed_by_id = {rec["id"]: rec for rec in failed_entries}
    ordered_failed = [failed_by_id[e["id"]] for e in entries if e["id"] in failed_by_id]

    report = _build_report(
        manifest_path=manifest_file,
        dest_dir=target_dir,
        entries=entries,
        verified_map=verified_map,
        failed_entries=ordered_failed,
        passes_used=passes_used,
    )
    report_path = Path(report_out).resolve() if report_out is not None else (target_dir / "gdc_verification_report.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    LOGGER.info(
        "Final result: verified=%d/%d | all_verified=%s | report=%s",
        report["verified_files"],
        report["total_files"],
        report["all_verified"],
        report_path,
    )
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="MD5-verify a GDC manifest directory and resume missing or corrupt downloads."
    )
    parser.add_argument("--manifest", type=Path, required=True, help="Path to GDC manifest TSV.")
    parser.add_argument("--dest-dir", type=Path, required=True, help="Directory holding UUID download folders.")
    parser.add_argument(
        "--gdc-client",
        type=str,
        default=None,
        help="Path or command name for gdc-client binary (defaults to gdc-client on PATH).",
    )
    parser.add_argument("--n-processes", type=int, default=2, help="gdc-client connection count.")
    parser.add_argument("--retry-amount", type=int, default=10, help="gdc-client retry count.")
    parser.add_argument("--wait-time", type=int, default=10, help="gdc-client retry wait seconds.")
    parser.add_argument("--max-passes", type=int, default=3, help="Maximum resume passes.")
    parser.add_argument("--hash-workers", type=int, default=8, help="Parallel MD5 hashing threads.")
    parser.add_argument("--verify-only", action="store_true", help="Only verify files without downloading.")
    parser.add_argument("--report-out", type=Path, default=None, help="Output path for JSON verification report.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point returning 0 iff all manifest files pass byte-size and MD5 verification."""
    args = parse_args(argv)
    report = run_verify_and_resume(
        manifest_path=args.manifest,
        dest_dir=args.dest_dir,
        gdc_client=args.gdc_client,
        n_processes=args.n_processes,
        retry_amount=args.retry_amount,
        wait_time=args.wait_time,
        max_passes=args.max_passes,
        hash_workers=args.hash_workers,
        verify_only=args.verify_only,
        report_out=args.report_out,
    )
    return 0 if report["all_verified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
