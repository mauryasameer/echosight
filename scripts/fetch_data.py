from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from collections.abc import Iterable, Iterator
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory, TemporaryFile
from typing import Any, Literal
from urllib.request import urlopen

try:
    from pyarrow.parquet import ParquetFile
except ImportError:
    # Colab includes PyArrow. Local Kaggle downloads do not require it.
    ParquetFile = None

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parent.parent / "src" / "data"
KAGGLE_CREDENTIALS = Path.home() / ".kaggle" / "kaggle.json"
DATASET_SLUG = "adityajn105/flickr8k"
HF_SHARD_ROOT = (
    "https://huggingface.co/datasets/tsystems/flickr8k/resolve/81fc5f3a41274c80f17b0406426d57cac57ce6fb/data"
)
HF_SHARD_URLS = tuple(f"{HF_SHARD_ROOT}/train-{index:05d}-of-00003.parquet" for index in range(3))


def _iter_hf_rows(urls: Iterable[str]) -> Iterator[dict[str, Any]]:
    if ParquetFile is None:
        raise RuntimeError("The Hugging Face source requires PyArrow. Install it with python -m pip install pyarrow.")

    for index, url in enumerate(urls, start=1):
        logger.info("Downloading Flickr8k shard %d", index)
        with TemporaryFile() as shard:
            with urlopen(url, timeout=60) as response:
                copyfileobj(response, shard)
            shard.seek(0)
            with ParquetFile(shard) as parquet:
                for batch in parquet.iter_batches(batch_size=64, columns=["image_filename", "image", "captions"]):
                    yield from batch.to_pylist()


def _write_hf_layout(rows: Iterable[dict[str, Any]], data_dir: Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=data_dir) as staging:
        staged_images = Path(staging) / "Images"
        staged_images.mkdir()
        staged_captions = Path(staging) / "captions.txt"
        with staged_captions.open("w", encoding="utf-8") as captions_file:
            captions_file.write("image,caption\n")
            for row in rows:
                filename = row["image_filename"]
                if Path(filename).name != filename or not filename.endswith(".jpg"):
                    raise ValueError(f"Invalid Flickr8k image filename: {filename!r}")
                (staged_images / filename).write_bytes(row["image"]["bytes"])
                for caption in row["captions"]:
                    # The training loader splits each line at its first comma.
                    single_line = " ".join(caption.splitlines())
                    captions_file.write(f"{filename},{single_line}\n")

        images_dir = data_dir / "Images"
        images_dir.mkdir(exist_ok=True)
        for image in staged_images.iterdir():
            image.replace(images_dir / image.name)
        staged_captions.replace(data_dir / "captions.txt")


def fetch_flickr8k_data(source: Literal["kaggle", "hf"] = "kaggle") -> Path:
    if source == "hf":
        _write_hf_layout(_iter_hf_rows(HF_SHARD_URLS), DATA_DIR)
        return DATA_DIR

    if not KAGGLE_CREDENTIALS.exists():
        print(
            f"error: Kaggle API credentials not found at {KAGGLE_CREDENTIALS}.\n"
            "Set up your Kaggle API token: https://www.kaggle.com/docs/api#authentication",
            file=sys.stderr,
        )
        sys.exit(1)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["kaggle", "datasets", "download", "-d", DATASET_SLUG, "-p", str(DATA_DIR), "--unzip"],
        check=True,
    )
    return DATA_DIR


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Download Flickr8k data for EchoSight training.")
    parser.add_argument("--source", choices=("kaggle", "hf"), default="kaggle", help="Dataset source (default: kaggle)")
    fetch_flickr8k_data(parser.parse_args().source)
