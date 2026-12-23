"""Cari token mirip secret di seluruh blob commit (tanpa mencetak isinya)."""
import re
import subprocess

PATTERNS = {
    "groq": re.compile(rb"gsk_[A-Za-z0-9_\-]{16,}"),
    "openai": re.compile(rb"sk-[A-Za-z0-9]{20,}"),
    "github_pat": re.compile(rb"gh[pousr]_[A-Za-z0-9]{20,}"),
}


def run(args: list[str]) -> bytes:
    return subprocess.run(args, capture_output=True).stdout


commits = run(["git", "rev-list", "feat/fastapi-docker"]).decode().split()
print(f"memindai {len(commits)} commit pada branch feat/fastapi-docker\n")

found = 0
for commit in commits:
    files = run(["git", "ls-tree", "-r", "--name-only", commit]).decode().splitlines()
    for path in files:
        blob = run(["git", "show", f"{commit}:{path}"])
        for name, pattern in PATTERNS.items():
            m = pattern.search(blob)
            if m:
                found += 1
                line_no = blob[: m.start()].count(b"\n") + 1
                print(f"  [{name}] commit {commit[:8]}  path {path}:{line_no}  "
                      f"panjang {len(m.group())} char, prefiks {m.group()[:4].decode()}***")

print(f"\ntotal temuan: {found}")
