"""Verify and safely materialize the small, metadata-free native replay archive."""

import argparse
import hashlib
import json
import tarfile
from pathlib import Path, PurePosixPath

from scripts.train_region_probe import digest

MAX_MEMBER = 40 * 1024**2
MAX_TOTAL = 100 * 1024**2


def materialize(archive, manifest, out):
    m = json.loads(manifest.read_text())
    expected = m["raw_archive_members"]
    if digest(archive) != m["raw_archive_sha256"]:
        raise ValueError("Raw replay archive digest mismatch")
    if out.exists() and any(out.iterdir()):
        raise ValueError("Use an empty replay directory")
    out.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, mode="r:gz") as tar:
        members = tar.getmembers()
        if len(members) != len(expected) or set(tar.getnames()) != set(expected):
            raise ValueError("Archive member set differs")
        total = 0
        for member in members:
            path = PurePosixPath(member.name)
            if (
                not member.isreg()
                or path.is_absolute()
                or ".." in path.parts
                or any(part.startswith("._") for part in path.parts)
                or member.pax_headers
                or member.uid
                or member.gid
                or member.uname
                or member.gname
                or member.mtime
                or not 0 <= member.size <= MAX_MEMBER
            ):
                raise ValueError(f"Unsafe or oversized replay member: {member.name}")
            total += member.size
            if total > MAX_TOTAL:
                raise ValueError("Replay archive uncompressed size budget exceeded")
            src = tar.extractfile(member)
            if src is None:
                raise ValueError("Missing archive payload")
            payload = src.read(MAX_MEMBER + 1)
            if (
                len(payload) != member.size
                or hashlib.sha256(payload).hexdigest() != expected[member.name]
            ):
                raise ValueError(f"Archive member hash mismatch: {member.name}")
            target = out.joinpath(*path.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(payload)
    return len(members)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    count = materialize(args.archive, args.manifest, args.out)
    print(f"Verified and materialized {count} regular replay members")


if __name__ == "__main__":
    main()
