"""Download and unpack the original ShoppingBench product corpus.

Run from any directory with Python 3.10+ and curl installed. Only a complete,
SHA-256-verified archive is extracted; interrupted downloads can be resumed.
"""
import gzip
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
RESOURCES = ROOT / "resources"
CACHE = ROOT / ".cache" / "shoppingbench"
FILENAME = "documents.jsonl.gz"
EXPECTED_SIZE = 1471795629
EXPECTED_SHA256 = "a0ba9a8618ce72a7b383a6de31acf6e5bf138873da0d13ad8a1a6b0271e8e9d1"
# Pin the mirror revision so evaluations use exactly the original corpus.
URL = (
    "https://huggingface.co/datasets/WJYBUPT/ShoppingBench/resolve/"
    "d76f4b3c72b601cfbea46e42c8cfb05a7f51db71/resources/documents.jsonl.gz"
)
CHUNK_SIZE = 8 * 1024 * 1024


def valid_archive(path):
    if not path.is_file() or path.stat().st_size != EXPECTED_SIZE:
        return False
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest() == EXPECTED_SHA256


def download_archive():
    CACHE.mkdir(parents=True, exist_ok=True)
    archive = CACHE / FILENAME
    partial = CACHE / (FILENAME + ".part")
    if valid_archive(archive):
        print(f"Using verified cached archive: {archive}")
        return archive
    # Support existing copies without modifying or deleting user files.
    legacy = RESOURCES / FILENAME
    if valid_archive(legacy):
        print(f"Using verified local archive: {legacy}")
        return legacy

    if partial.exists() and partial.stat().st_size >= EXPECTED_SIZE:
        if valid_archive(partial):
            partial.replace(archive)
            return archive
        partial.unlink()

    if shutil.which("curl") is None:
        raise RuntimeError("curl is required to download the product corpus.")
    print("Downloading the ShoppingBench corpus from Hugging Face...", flush=True)
    subprocess.run(
        ["curl", "--fail", "--location", "--retry", "3", "--connect-timeout", "30",
         "--continue-at", "-", "--output", str(partial), URL],
        check=True,
    )
    if not valid_archive(partial):
        partial.unlink()
        raise RuntimeError("Downloaded archive failed the size or SHA-256 check. Retry the download.")
    partial.replace(archive)
    return archive


def prepare_data():
    RESOURCES.mkdir(parents=True, exist_ok=True)
    output = RESOURCES / "documents.jsonl"
    if output.is_file() and output.stat().st_size > 0:
        print(f"Using existing corpus: {output} (not revalidated)")
        return

    archive = download_archive()
    print(f"Verified archive. Extracting to {output}...", flush=True)
    # Use a temporary file on the same filesystem, so an interrupted extraction
    # never replaces the final corpus with a partially written file.
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=RESOURCES, prefix=".documents-", suffix=".tmp", delete=False
        ) as dest:
            temp_path = Path(dest.name)
            with gzip.open(archive, "rb") as source:
                shutil.copyfileobj(source, dest, length=CHUNK_SIZE)
        if temp_path.stat().st_size == 0:
            raise RuntimeError("Extracted corpus is empty.")
        os.replace(temp_path, output)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()
    print(f"Corpus ready: {output}")


if __name__ == "__main__":
    try:
        prepare_data()
    except (OSError, EOFError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"ShoppingBench data setup failed: {exc}", file=sys.stderr)
        sys.exit(1)
