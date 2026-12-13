import os
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import fetch_data
from src.services.data_service import load_captions

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_default_cli_exits_when_no_kaggle_credentials(tmp_path):
    result = subprocess.run(
        [sys.executable, "-m", "scripts.fetch_data"],
        cwd=PROJECT_ROOT,
        env={**os.environ, "HOME": str(tmp_path)},
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 1
    assert "Kaggle API credentials not found" in result.stderr


def test_cli_accepts_public_source(tmp_path):
    result = subprocess.run(
        [sys.executable, "-m", "scripts.fetch_data", "--source", "hf", "--help"],
        cwd=PROJECT_ROOT,
        env={**os.environ, "HOME": str(tmp_path)},
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 0
    assert "{kaggle,hf}" in result.stdout


@pytest.fixture
def hf_rows():
    return [
        {
            "image_filename": "123_a.jpg",
            "image": {"bytes": b"first image", "path": None},
            "captions": ['A child says "hello," then waves.', "A child\nwaves."],
        },
        {
            "image_filename": "456_b.jpg",
            "image": {"bytes": b"second image", "path": "456_b.jpg"},
            "captions": ["A dog runs."],
        },
    ]


def test_hf_rows_write_training_layout(tmp_path, hf_rows):
    fetch_data._write_hf_layout(iter(hf_rows), tmp_path)

    images_dir = tmp_path / "Images"
    captions_file = tmp_path / "captions.txt"
    assert {path.name: path.read_bytes() for path in images_dir.iterdir()} == {
        "123_a.jpg": b"first image",
        "456_b.jpg": b"second image",
    }
    assert captions_file.read_text() == (
        'image,caption\n123_a.jpg,A child says "hello," then waves.\n123_a.jpg,A child waves.\n456_b.jpg,A dog runs.\n'
    )
    captions = load_captions(str(captions_file), str(images_dir))
    assert captions["Captions"].tolist() == [
        'A child says "hello," then waves.',
        "A child waves.",
        "A dog runs.",
    ]
    assert captions["Path"].tolist() == [
        str(images_dir / "123_a.jpg"),
        str(images_dir / "123_a.jpg"),
        str(images_dir / "456_b.jpg"),
    ]


def test_hf_reader_consumes_parquet_shards(tmp_path, hf_rows):
    arrow = pytest.importorskip("pyarrow")
    parquet = pytest.importorskip("pyarrow.parquet")
    urls = []
    for index, row in enumerate(hf_rows):
        shard = tmp_path / f"shard-{index}.parquet"
        parquet.write_table(arrow.Table.from_pylist([row]), shard)
        urls.append(shard.as_uri())

    assert list(fetch_data._iter_hf_rows(urls)) == hf_rows
