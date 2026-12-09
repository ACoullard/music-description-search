"""
Rebuild song_data/corpus_400k.csv by running kaggle_400k_code as a private script on Kaggle,
where the Genius dataset lives, then download its output and rebuild the BM25 indexes (word and phonetic).

Requires a Kaggle API token (kaggle.com/settings/api): KAGGLE_API_TOKEN in .env,
or saved to ~/.kaggle/access_token.

Usage:
  uv run build_corpus.py
"""

import json
import os
import shutil
import tempfile
import time
from pathlib import Path

from dotenv import load_dotenv

# Importing kaggle authenticates immediately, so KAGGLE_API_TOKEN must be loaded first.
load_dotenv()
from kaggle.api.kaggle_api_extended import KaggleApi  # noqa: E402
from kagglesdk.kernels.types.kernels_enums import KernelWorkerStatus  # noqa: E402

from bm25_baselines import CORPUS, build_indexes  # noqa: E402
import phonetic  # noqa: E402

SCRIPT = Path("kaggle_400k_code")
DATASET = "carlosgdcj/genius-song-lyrics-with-language-information"
KERNEL_SLUG = "genius-corpus-400k"
POLL_SECONDS = 30


def push(api: KaggleApi, kernel: str) -> int:
    """Uploads SCRIPT as a new version of the kernel, which starts a run; returns the version number."""
    with tempfile.TemporaryDirectory() as folder:
        shutil.copy(SCRIPT, Path(folder, "script.py"))
        Path(folder, api.KERNEL_METADATA_FILE).write_text(json.dumps({
            "id": kernel, "title": KERNEL_SLUG, "code_file": "script.py",
            "language": "python", "kernel_type": "script", "is_private": True,
            "enable_gpu": False, "enable_internet": False, "dataset_sources": [DATASET],
        }))
        response = api.kernels_push(folder)
    print(f"pushed {response.url}")
    return response.version_number


def wait(api: KaggleApi, kernel_version: str):
    start = time.monotonic()
    while (status := api.kernels_status(kernel_version)).status in (
            KernelWorkerStatus.QUEUED, KernelWorkerStatus.RUNNING):
        print(f"  {status.status.name.lower()} ({(time.monotonic() - start) / 60:.0f} min)", flush=True)
        time.sleep(POLL_SECONDS)
    if status.status != KernelWorkerStatus.COMPLETE:
        raise SystemExit(f"kernel {status.status.name.lower()}: {status.failure_message}")


def download(api: KaggleApi, kernel: str):
    """Downloads beside CORPUS first, so a failed download leaves the old corpus intact."""
    with tempfile.TemporaryDirectory(dir=CORPUS.parent) as staging:
        api.kernels_output(kernel, path=staging, file_pattern=f"^{CORPUS.name}$", force=True)
        os.replace(Path(staging, CORPUS.name), CORPUS)
    print(f"downloaded {CORPUS} ({CORPUS.stat().st_size / 1e6:,.0f} MB)")


def main():
    api = KaggleApi()
    api.authenticate()
    kernel = f"{api.get_config_value(api.CONFIG_NAME_USER)}/{KERNEL_SLUG}"

    version = push(api, kernel)
    wait(api, f"{kernel}/{version}")
    CORPUS.parent.mkdir(exist_ok=True)
    download(api, kernel)
    build_indexes()
    phonetic.build()


if __name__ == "__main__":
    main()
