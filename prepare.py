#!/usr/bin/env python3
"""Create a new, pinned Strata source tree without touching an existing installation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parent
REV = "e1fa6a33bd11fb906cc256f83fb0851dfa2f3f57"
TREE = "0ca364e6d3313b8475bb7b404ffe8ee7b5d61f06"
URL = f"https://codeload.github.com/Niko1221/Strata/tar.gz/{REV}"
ARCHIVE_SHA256 = "a49a3187525ab458d1b3ae73768e057f41f9082ea248e44c276f74138ab998b9"


def sha(path):
    if not path.exists():
        return None
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(tree, stage):
    for name, hashes in json.loads((ROOT / "files.json").read_text()).items():
        path = tree / name
        if not path.resolve().is_relative_to(tree) or path.is_symlink() or sha(path) != hashes[stage]:
            raise SystemExit(f"Unexpected {stage} content in {name}")


def prepare(work, archive=None, checkout=None):
    if work.exists() or work.is_symlink():
        raise SystemExit(f"{work} already exists. Choose a new --work directory.")
    if not shutil.which("git"):
        raise SystemExit("Install git first.")
    work.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work.parent, prefix=".strata-") as directory:
        tmp = Path(directory)
        if checkout:
            def git(*args):
                return subprocess.check_output(["git","-C",str(checkout),*args], text=True).strip()
            if git("rev-parse", REV + "^{tree}") != TREE:
                raise SystemExit("Checkout does not contain the pinned Strata tree")
            archive = tmp / "source.tar"
            git("archive", "--format=tar", "--prefix=Strata/", "--output="+str(archive), REV)
        else:
            if not archive:
                archive = tmp / "source.tar.gz"
                print("Downloading", URL, flush=True)
                with urllib.request.urlopen(URL, timeout=120) as source, archive.open("xb") as target:
                    while chunk := source.read(1024 * 1024):
                        if target.tell()+len(chunk) > 96 * 1024 * 1024:
                            raise SystemExit("Unexpected archive size")
                        target.write(chunk)
            if sha(archive) != ARCHIVE_SHA256:
                raise SystemExit("Archive digest mismatch. Use --checkout with an official Git clone.")
        bundle = tmp / "bundle"
        with tarfile.open(archive) as source:
            for entry in source:
                if not (entry.isfile() or entry.isdir()):
                    raise SystemExit("Unexpected archive member")
                source.extract(entry, path=bundle, filter="data")
        tree = bundle / ("Strata" if checkout else "Strata-"+REV)
        verify(tree, "before")
        shutil.copytree(tree / "terminal/tools/vision/own", bundle / "baseline")
        patch = ROOT / "patches/native-video.patch"
        # --no-index keeps this independent of any enclosing Git working tree.
        env = {k:v for k,v in os.environ.items() if not k.startswith("GIT_")}
        env["GIT_CEILING_DIRECTORIES"] = str(bundle)
        for mode in (["--check"], []):
            subprocess.run(["git","apply","--no-index",*mode,str(patch)],cwd=tree,env=env,check=True)
        for name, hashes in json.loads((ROOT / "files.json").read_text()).items():
            if hashes["before"] is None:
                path = tree / name
                path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / "overlay" / name, path)
        verify(tree, "after")
        if tree.name != "Strata":
            tree.rename(bundle / "Strata")
        bundle.rename(work)
    print("Verified", work / "Strata", "at", REV, "+ native video")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=ROOT / ".work")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--archive", type=Path, help="Local copy of the exact codeload archive")
    group.add_argument("--checkout", type=Path, help="Existing Git clone containing the pinned commit")
    options = parser.parse_args()
    prepare(options.work.absolute(), options.archive, options.checkout)
