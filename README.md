# EchoSight

![EchoSight image-captioning to spoken-audio workflow](docs/assets/echosight-hero.png)

[![Version](https://img.shields.io/badge/version-0.2.0-blue)](CHANGELOG.md)
[![CI](https://github.com/mauryasameer/echosight/actions/workflows/ci.yml/badge.svg)](https://github.com/mauryasameer/echosight/actions)
[![Python](https://img.shields.io/badge/python-3.12-3776AB)](https://www.python.org)
[![License](https://img.shields.io/badge/license-MIT-informational)](LICENSE)

Image captioning (InceptionV3 → Bahdanau attention → GRU decoder, trained on Flickr8k)
with GenAI description enrichment and real text-to-speech, built on
[meerax](https://github.com/mauryasameer/the-forge). Completes the assistive use case the
source notebook's name implied but never built: caption → LLM-expanded description →
spoken audio, packaged as a self-contained HTML report.

## Setup

pip install -r requirements.txt

## Data

```sh
python -m scripts.fetch_data               # requires ~/.kaggle/kaggle.json
python -m scripts.fetch_data --source hf   # public mirror, requires PyArrow
```

Both sources populate `src/data/Images/` and `src/data/captions.txt`. Install
PyArrow with `python -m pip install pyarrow` if it is missing in your local environment.

## Train on Colab

Train on a Google Colab GPU from your laptop with [phantomgpu](https://github.com/mauryasameer/phantomgpu) (v0.2, in development):

```sh
phantomgpu run --gpu t4 -m --requirements requirements-colab.txt \
  --exclude 'src/data/**' --exclude 'checkpoints/**' --exclude 'reports/**' \
  --exclude 'phantomgpu-out/**' \
  --fetch checkpoints src.app -- --mode train --fetch-flickr8k --epochs 20 \
  --feature-cache-dir /tmp/echosight-features
```

`--fetch-flickr8k` downloads the public mirror inside the same Colab runtime before
training starts. Colab supplies PyArrow, TensorFlow and Keras. Training makes no LLM
calls and requires no dataset credentials. The feature cache stays on Colab, and
`--fetch checkpoints` retrieves the trained model checkpoints and tokenizer.

## Usage

python -m src.app --mode train --epochs 10
python -m src.app --mode caption --image path/to/image.jpg --beam
python -m src.app --mode caption --image path/to/image.jpg --eval --reference-caption "a dog running in the grass"

## 🐳 Docker

docker compose build
docker compose run echosight python -m src.app --mode caption --image src/data/Images/example.jpg

## ⚖️ Governance

See [GOVERNANCE.md](./GOVERNANCE.md) for intended use, the explainability boundary,
fairness limitations, LLM controls, audit trail, and regulatory framing.

## License

Distributed under the MIT License. See `LICENSE` for more information.
