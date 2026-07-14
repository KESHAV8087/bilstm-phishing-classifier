"""Download the phishing URL dataset from Kaggle.

Prerequisites:
    1. pip install kaggle (already in requirements.txt)
    2. Kaggle API token in ~/.kaggle/kaggle.json (or set KAGGLE_USERNAME
       and KAGGLE_KEY environment variables)
       See: https://github.com/Kaggle/kaggle-api#api-credentials

Usage:
    python scripts/download_data.py

Downloads to the data/ directory.
"""

import os
import subprocess
import sys
from pathlib import Path


DATASET_SLUG = "taruntiwarihp/phishing-site-urls"
TARGET_DIR = Path("data")


def check_credentials() -> bool:
    """Verify Kaggle credentials are set up."""
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    env_creds = os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY")

    if kaggle_json.exists() or env_creds:
        return True

    print("ERROR: Kaggle API credentials not found.\n")
    print("Set them up one of these two ways:")
    print("  1. Download kaggle.json from https://www.kaggle.com/settings")
    print("     and place it at ~/.kaggle/kaggle.json")
    print("     (chmod 600 ~/.kaggle/kaggle.json)")
    print("  2. Set environment variables:")
    print("     export KAGGLE_USERNAME=your_username")
    print("     export KAGGLE_KEY=your_api_key")
    print()
    print("See https://github.com/Kaggle/kaggle-api#api-credentials for details.")
    return False


def main() -> int:
    if not check_credentials():
        return 1

    TARGET_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Downloading {DATASET_SLUG} into {TARGET_DIR}/ ...")
    try:
        subprocess.run(
            [
                "kaggle",
                "datasets",
                "download",
                "-d",
                DATASET_SLUG,
                "-p",
                str(TARGET_DIR),
                "--unzip",
            ],
            check=True,
        )
    except subprocess.CalledProcessError as e:
        print(f"ERROR: Kaggle download failed: {e}")
        return 1
    except FileNotFoundError:
        print("ERROR: 'kaggle' command not found. Install with: pip install kaggle")
        return 1

    print("\nDone. Files in data/:")
    for p in sorted(TARGET_DIR.iterdir()):
        print(f"  {p.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
