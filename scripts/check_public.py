"""Check the Git index and the files that a normal git add would include."""

import hashlib
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAX_SIZE = 1024 * 1024
PRIVATE = re.compile(
    rb"(?i)(?:/(?:home|mnt|Users|Volumes|run/media|root)/|[A-Z]:[\\/]Users[\\/]|"
    rb"-----BEGIN (?:[A-Z]+ )*PRIVATE KEY-----|(?:gh[pousr]_|github_pat_|hf_)[a-z0-9_]{20,})"
)
CONTACT = re.compile(
    rb"(?i)https?://[^\s/]+:[^\s/]+@|[a-z0-9._%+-]{1,64}@[a-z0-9.-]+\.[a-z]{2,}\b"
)
OBSOLETE = re.compile(rb"(?i)(?:anime" + rb"restore|cel" + rb"refine)")
LOCAL = {"data", "runs", ".local", ".venv", "weights", "checkpoints", "dist", "build"}
# Only the six pinned comparison crops are included. Anime imagery is excluded from MIT.
DEMO_SHA256 = {
    "assets/flare-4k-bilinear.png": "70586247d1da7c2217ff95021d4e65d8ff51cdeee160041a287e0ee5b60dd919",
    "assets/flare-4k-quality.png": "5e900d653789d4ff9f735ffa9e1402ae459b9b1d262f5dcdfc69fddcd4b04e77",
    "assets/fringe-4k-bilinear.png": "92a50d16b2f7d4a5e733c9fbc57c5765af582da10b87fc978a9b9156fd5405af",
    "assets/fringe-4k-quality.png": "1cc9a9419a195a91bb05a485063c51b589611f1370a879bb4fac1e87692759cd",
    "assets/witch-4k-bilinear.png": "1fc02baef5377b4ebdebc99d6eec60c2b2d6ce58a020d972a799440df5afb160",
    "assets/witch-4k-quality.png": "ec14a40598fdaac10b11350479329950c79bbd937c79f4cf4fcf2a160f8e3f5d"
}


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def check(name, oid=None):
    path = ROOT / name
    if name.split("/", 1)[0] in LOCAL:
        return "local-only directory"
    if oid is None:
        if path.is_symlink() or not path.is_file():
            return "not a regular file"
        size = path.stat().st_size
    else:
        size = int(git("cat-file", "-s", oid))
    if size > MAX_SIZE:
        return "over 1 MiB"
    data = path.read_bytes() if oid is None else git("cat-file", "blob", oid)
    if name in DEMO_SHA256:
        if hashlib.sha256(data).hexdigest() != DEMO_SHA256[name]:
            return "unreviewed demo image"
        return None
    if b"\0" in data:
        return "binary content"
    if OBSOLETE.search(os.fsencode(name)) or OBSOLETE.search(data):
        return "obsolete project name"
    for value in (os.fsencode(name), data):
        if PRIVATE.search(value) or (b"@" in value and CONTACT.search(value)):
            return "possible private path or credential"
    return None


def main():
    issues = []
    names = set()
    # Inspect staged bytes even if the working copy was subsequently cleaned.
    for record in git("ls-files", "--stage", "-z").split(b"\0"):
        if not record:
            continue
        info, raw = record.split(b"\t", 1)
        mode, oid, stage = info.decode().split()
        name = os.fsdecode(raw)
        names.add(name)
        if mode not in {"100644", "100755"} or stage != "0":
            issues.append((name, "unsupported index entry"))
        elif reason := check(name, oid):
            issues.append((name, "index: " + reason))
    for raw in git("ls-files", "--cached", "--others", "--exclude-standard", "-z").split(b"\0"):
        if raw:
            name = os.fsdecode(raw)
            names.add(name)
            if os.path.lexists(ROOT / name) and (reason := check(name)):
                issues.append((name, "worktree: " + reason))
    for raw in git("ls-files", "--cached", "--ignored", "--exclude-standard", "-z").split(b"\0"):
        if raw:
            issues.append((os.fsdecode(raw), "ignored file in index"))
    for name, reason in issues:
        print(f"{name!r}: {reason}", file=sys.stderr)
    print(f"Checked {len(names)} paths, found {len(issues)} issues.")
    return int(bool(issues))


if __name__ == "__main__":
    sys.exit(main())
