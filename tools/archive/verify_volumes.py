"""Verify and safely extract EMAformer export tar volumes using only stdlib.

Manifest schema (all tar members must be regular files, with no directory entries):
{"schema":"emaformer-export-v1","volumes":[{"name":"main288_001.tar",
 "bytes":10240,"sha256":"<64 hex>","members":[
 {"path":"emaformer/results/example.json","bytes":2,"sha256":"<64 hex>"}]}]}

Paths across volumes must be disjoint, Windows-safe POSIX paths rooted at
emaformer/. The emaformer/env tree is excluded. Existing correct files are
rehashed and skipped. Interrupted .part files resume only after their prefixes
match the verified tar. Conflicting files are preserved and cause failure.
No cloud access, model loading, training, or file deletion is performed.
"""
from __future__ import annotations

import argparse
import contextlib
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import sys
import tarfile
import uuid

SCHEMA = "emaformer-export-v1"
CHUNK = 4 * 1024 * 1024
RESERVED = {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"}
RESERVED.update("COM" + str(n) for n in range(10))
RESERVED.update("LPT" + str(n) for n in range(10))


class VerificationError(ValueError):
    pass


def disk_path(value):
    """Use extended paths for every Windows filesystem call, including exFAT."""
    value = os.path.abspath(os.fspath(value))
    if os.name == "nt" and not value.startswith("\\\\?\\"):
        return "\\\\?\\UNC\\" + value[2:] if value.startswith("\\\\") else "\\\\?\\" + value
    return value


def no_reparse(value):
    """Reject symlinks/junctions in all existing ancestors and the target."""
    value = Path(disk_path(value))
    for item in list(reversed(value.parents)) + [value]:
        try:
            info = os.lstat(item)
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
            raise VerificationError("Symlink or reparse point is forbidden: " + str(item))


def safe_member_path(value):
    if not isinstance(value, str) or not value or "\\" in value or "\0" in value:
        raise VerificationError("Invalid member path")
    parts = value.split("/")
    if len(parts) < 2 or parts[0] != "emaformer" or parts[1].casefold() == "env":
        raise VerificationError("Member must be under emaformer/ and outside emaformer/env/: " + value)
    for part in parts:
        if part in ("", ".", "..") or len(part) > 255 or part[-1:] in (".", " "):
            raise VerificationError("Unsafe path component: " + value)
        if any(ord(c) < 32 or c in '<>:"|?*' for c in part):
            raise VerificationError("Windows-unsafe path: " + value)
        # Include Windows' legacy superscript device-name aliases.
        base = part.split(".", 1)[0].upper()
        if base in RESERVED or re.fullmatch(r"(?:COM|LPT)[\u00b9\u00b2\u00b3]", base):
            raise VerificationError("Reserved Windows filename: " + value)
    return value


def number(value):
    if type(value) is not int or value < 0:
        raise VerificationError("bytes must be a nonnegative integer")
    return value


def digest_string(value):
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-fA-F]{64}", value) is None:
        raise VerificationError("Invalid SHA256")
    return value.lower()


def reject_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise VerificationError("Duplicate JSON key: " + key)
        result[key] = value
    return result


def load_manifest(path):
    no_reparse(path)
    with open(disk_path(path), "r", encoding="utf-8-sig") as handle:
        raw = json.load(handle, object_pairs_hook=reject_duplicate_keys)
    if not isinstance(raw, dict) or raw.get("schema") != SCHEMA:
        raise VerificationError("Expected schema " + SCHEMA)
    volumes = raw.get("volumes")
    if not isinstance(volumes, list) or not volumes:
        raise VerificationError("volumes must be a nonempty list")
    names, paths, file_keys, parent_keys = set(), set(), set(), set()
    for volume in volumes:
        if not isinstance(volume, dict):
            raise VerificationError("Invalid volume entry")
        name = volume.get("name")
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*\.tar", name):
            raise VerificationError("Volume name must be a plain .tar basename")
        if name.casefold() in names or name.split(".", 1)[0].upper() in RESERVED:
            raise VerificationError("Duplicate or reserved volume name")
        names.add(name.casefold())
        number(volume.get("bytes"))
        volume["sha256"] = digest_string(volume.get("sha256"))
        members = volume.get("members")
        if not isinstance(members, list) or not members:
            raise VerificationError("Each volume needs a nonempty members list")
        for member in members:
            if not isinstance(member, dict):
                raise VerificationError("Invalid member entry")
            path = safe_member_path(member.get("path"))
            key = path.casefold()
            if key in paths:
                raise VerificationError("Duplicate or case-colliding member across volumes: " + path)
            paths.add(key)
            file_keys.add(key)
            parts = key.split("/")
            parent_keys.update("/".join(parts[:i]) for i in range(1, len(parts)))
            number(member.get("bytes"))
            member["sha256"] = digest_string(member.get("sha256"))
    if file_keys & parent_keys:
        raise VerificationError("A member file is another member's parent")
    return raw


def file_sha(path):
    digest = hashlib.sha256()
    with open(disk_path(path), "rb") as handle:
        for block in iter(lambda: handle.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_outer(path, volume):
    no_reparse(path)
    info = os.stat(disk_path(path))
    if not stat.S_ISREG(info.st_mode) or info.st_size != volume["bytes"]:
        raise VerificationError("Volume file type/size mismatch: " + volume["name"])
    if file_sha(path) != volume["sha256"]:
        raise VerificationError("Volume SHA256 mismatch: " + volume["name"])


def tar_files(archive, volume):
    expected = {m["path"]: m for m in volume["members"]}
    seen = set()
    for item in archive:
        name = safe_member_path(item.name)
        if item.type not in (tarfile.REGTYPE, tarfile.AREGTYPE) or item.issparse():
            raise VerificationError("Only ordinary regular-file tar members are permitted: " + name)
        if name in seen or name not in expected:
            raise VerificationError("Duplicate or unlisted tar member: " + name)
        seen.add(name)
        record = expected[name]
        if item.size != record["bytes"]:
            raise VerificationError("Tar member size mismatch: " + name)
        source = archive.extractfile(item)
        if source is None:
            raise VerificationError("Unreadable tar member: " + name)
        with source:
            yield item, record, source
    if seen != set(expected):
        raise VerificationError("Tar is missing declared members")


def verify_members(path, volume):
    # r| deliberately accepts uncompressed tar only and never calls extract().
    with tarfile.open(disk_path(path), "r|", bufsize=CHUNK) as archive:
        for item, record, source in tar_files(archive, volume):
            digest, count = hashlib.sha256(), 0
            for block in iter(lambda: source.read(CHUNK), b""):
                count += len(block)
                digest.update(block)
            if count != record["bytes"] or digest.hexdigest() != record["sha256"]:
                raise VerificationError("Member SHA256/length mismatch: " + item.name)


def ensure_directory(path):
    no_reparse(path)
    os.makedirs(disk_path(path), exist_ok=True)
    no_reparse(path)


@contextlib.contextmanager
def extraction_lock(destination):
    ensure_directory(destination)
    lock_path = Path(destination) / ".emaformer-extraction.lock"
    no_reparse(lock_path)
    with open(disk_path(lock_path), "a+b") as handle:
        if os.fstat(handle.fileno()).st_size == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            handle.seek(0)
            if os.name == "nt":
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle, fcntl.LOCK_UN)


def extract_verified(path, volume, destination, *, strip_emaformer_prefix=False):
    extracted, skipped, resumed = 0, 0, 0
    partial_root = Path(destination) / ".emaformer-transfer-partials"
    ensure_directory(partial_root)
    with tarfile.open(disk_path(path), "r|", bufsize=CHUNK) as archive:
        for item, record, source in tar_files(archive, volume):
            # tar_files has already validated the complete rooted member path.
            # Optionally remove exactly the one required emaformer/ leader so
            # the physical destination stays below Windows MAX_PATH.
            parts = safe_member_path(item.name).split("/")
            target_parts = parts[1:] if strip_emaformer_prefix else parts
            target = Path(destination).joinpath(*target_parts)
            no_reparse(target)
            if os.path.lexists(disk_path(target)):
                if not os.path.isfile(disk_path(target)) or os.path.getsize(disk_path(target)) != record["bytes"] or file_sha(target) != record["sha256"]:
                    raise VerificationError("Existing output conflicts; preserved: " + str(target))
                skipped += 1
                continue
            ensure_directory(target.parent)
            part_id = hashlib.sha256(item.name.encode("utf-8")).hexdigest()
            part = partial_root / (part_id + ".part")
            no_reparse(part)
            part_exists = os.path.lexists(disk_path(part))
            prior = os.path.getsize(disk_path(part)) if part_exists else 0
            if prior > record["bytes"]:
                raise VerificationError("Oversize partial file; preserved: " + str(part))
            digest = hashlib.sha256()
            # Check every existing prefix byte before appending anything.
            if prior:
                with open(disk_path(part), "rb") as saved:
                    remaining = prior
                    while remaining:
                        block = source.read(min(CHUNK, remaining))
                        if not block or saved.read(len(block)) != block:
                            raise VerificationError("Partial prefix mismatch; preserved: " + str(part))
                        digest.update(block)
                        remaining -= len(block)
                resumed += 1
            with open(disk_path(part), "ab" if part_exists else "xb") as output:
                count = prior
                for block in iter(lambda: source.read(CHUNK), b""):
                    output.write(block)
                    digest.update(block)
                    count += len(block)
                output.flush()
                os.fsync(output.fileno())
            if count != record["bytes"] or digest.hexdigest() != record["sha256"]:
                raise VerificationError("Extracted content mismatch; partial preserved: " + item.name)
            no_reparse(target)
            if os.path.lexists(disk_path(target)):
                raise VerificationError("Output appeared during extraction; preserved both files")
            os.rename(disk_path(part), disk_path(target))
            # Read from the destination device again, detecting write errors too.
            if file_sha(target) != record["sha256"]:
                raise VerificationError("Destination readback hash mismatch: " + item.name)
            extracted += 1
    return {"extracted_files": extracted, "existing_files_reverified": skipped,
            "resumed_partial_files": resumed}


def run(manifest_path, destination, verify_only=False, selected=None, *, strip_emaformer_prefix=False):
    manifest_path = Path(os.path.abspath(manifest_path))
    destination = Path(os.path.abspath(destination))
    manifest = load_manifest(manifest_path)
    names = {v["name"] for v in manifest["volumes"]}
    if selected and not set(selected) <= names:
        raise VerificationError("Unknown requested volume name")
    report = {"schema": SCHEMA, "kind": "local_volume_verification",
              "manifest": str(manifest_path), "manifest_sha256": file_sha(manifest_path),
              "destination": str(destination), "verify_only": verify_only,
              "strip_emaformer_prefix": strip_emaformer_prefix,
              "volumes": [], "all_manifest_volumes_verified": False,
              "training_started": False, "deletion_performed": False}
    lock = contextlib.nullcontext() if verify_only else extraction_lock(destination)
    with lock:
        for volume in manifest["volumes"]:
            if selected and volume["name"] not in selected:
                continue
            path = manifest_path.parent / volume["name"]
            print("Verifying " + volume["name"], flush=True)
            verify_outer(path, volume)
            verify_members(path, volume)
            row = {"name": volume["name"], "bytes": volume["bytes"],
                   "sha256": volume["sha256"], "verified_members": len(volume["members"]),
                   "outer_hash_verified": True, "member_hashes_verified": True}
            if not verify_only:
                # The first pass checked every member before any extraction;
                # extraction checks content again and reads destination back.
                row.update(extract_verified(path, volume, destination, strip_emaformer_prefix=strip_emaformer_prefix))
            report["volumes"].append(row)
    report["all_manifest_volumes_verified"] = len(report["volumes"]) == len(manifest["volumes"])
    report["all_manifest_members_extracted_and_verified"] = not verify_only and report["all_manifest_volumes_verified"]
    report["verified_regular_files"] = sum(v["verified_members"] for v in report["volumes"])
    report["note"] = "Transport/member verification only. Run the independent strict EMAformer aggregator afterward; this report alone does not claim288 training runs or scientific reproduction completion."
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path(__file__).parent / "export_manifest.json")
    parser.add_argument("--destination", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--strip-emaformer-prefix", action="store_true",
                        help="Extract contents directly below destination, removing exactly emaformer/ from each validated path")
    parser.add_argument("--volumes", nargs="+", help="Exact selected .tar basenames; omitted means all")
    parser.add_argument("--report", type=Path, help="New report path, never overwritten")
    args = parser.parse_args()
    destination = args.destination or args.manifest.parent / "extracted"
    try:
        report = run(args.manifest, destination, args.verify_only, args.volumes,
                     strip_emaformer_prefix=args.strip_emaformer_prefix)
        report["verified_utc"] = datetime.now(timezone.utc).isoformat()
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        report_path = args.report or args.manifest.parent / ("verification_" + stamp + "_" + uuid.uuid4().hex[:8] + ".json")
        ensure_directory(report_path.parent)
        no_reparse(report_path)
        with open(disk_path(report_path), "x", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        print(json.dumps({"verified_volumes": len(report["volumes"]),
                          "verified_files": report["verified_regular_files"],
                          "all_volumes": report["all_manifest_volumes_verified"],
                          "report": str(report_path)}, ensure_ascii=True))
        return 0
    except (OSError, ValueError, KeyError, tarfile.TarError) as error:
        print("FAILED; existing files and partials preserved: " + str(error), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
