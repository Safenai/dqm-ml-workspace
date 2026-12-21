# Running without network

Some processors use pretrained models that are downloaded the first time a
job uses them, then read from a local cache. On a machine that cannot reach
the internet, fill these caches on a connected machine, copy them, and point
DQM-ML at the copy. The configuration does not change: the built-in names
and their pinned commits stay the same.

## What is downloaded, and where

| Processor | Model | Downloaded from | Cache |
|-----------|-------|-----------------|-------|
| [`text_tokens`](metrics/text_tokens.md) with a built-in tokenizer | The `tokenizer.json` of the repository, at its pinned commit (0.5–2 MB) | Hugging Face Hub | `HF_HOME` (default `~/.cache/huggingface`) |
| [`text_embedding`](metrics/text_embedding.md) | `antoinelouis/french-me5-small` at its pinned commit (about 144 MB) | Hugging Face Hub | `HF_HOME` (default `~/.cache/huggingface`) |
| [`features_embeddings`](metrics/features_embeddings.md) (image Embedding) | The default ImageNet weights of `model.arch` (`resnet18`: about 45 MB) | torchvision (PyTorch download server) | `TORCH_HOME` (default `~/.cache/torch`), in `hub/checkpoints/` |

Both defaults follow `XDG_CACHE_HOME` when it is set
(`$XDG_CACHE_HOME/huggingface`, `$XDG_CACHE_HOME/torch`).

A `text_tokens` processor given the path of a `tokenizer.json` downloads
nothing (see [Your own `tokenizer.json`](metrics/text_tokens.md#your-own-tokenizerjson)).
The other processors use no model.

The built-in Hugging Face models are pinned to a commit. The torchvision
weights are the default weights of the installed torchvision version:
fill the cache with the **same DQM-ML and torchvision versions** as the
machine without network, or the expected weights file may differ.

## 1. Fill the caches on a connected machine

Install the same DQM-ML version and extras as on the target machine
(`dqm-ml[encoders]` for the tokenizers, `dqm-ml[pytorch]` for
`text_embedding` and the image Embedding), then download into a fresh
folder. Keep the lines of the models your configurations use:

```bash
export HF_HOME="$PWD/dqm-ml-models/huggingface"
export TORCH_HOME="$PWD/dqm-ml-models/torch"

python - <<'EOF'
from huggingface_hub import hf_hub_download

# text_tokens: built-in tokenizers (repository, pinned commit)
for repository, commit in [
    ("google-bert/bert-base-uncased", "86b5e0934494bd15c9632b12f734a8a67f723594"),
    ("google-bert/bert-base-multilingual-cased", "3f076fdb1ab68d5b2880cb87a0886f315b8146f8"),
    ("almanach/camembert-base", "a75967561c78f2aa81cc41045378d3b4ee25af9e"),
]:
    hf_hub_download(repository, "tokenizer.json", revision=commit)

# text_embedding: the built-in sentence model at its pinned commit
from sentence_transformers import SentenceTransformer

SentenceTransformer("antoinelouis/french-me5-small", revision="1605fe3b64cb22dde93f30e8fbfb1889742d2753")

# features_embeddings: the default weights of each model.arch you use
import torchvision

for arch in ["resnet18"]:
    torchvision.models.get_model(arch, weights="DEFAULT")
EOF
```

These are the calls DQM-ML makes itself, so the cache holds exactly the
files a job reads. Running your own job once on a sample of the data, with
the same two variables set, fills the same caches.

## 2. Copy the caches

Copy the whole `dqm-ml-models` folder to the machine without network,
keeping its symbolic links: the Hugging Face cache stores each file once and
links to it from the model's folder, and recent `huggingface_hub` versions
keep large files in a folder shared by every model (`hub/blobs/`). Copy the
whole folder, not one model's subfolder:

```bash
tar -czf dqm-ml-models.tar.gz dqm-ml-models
# on the machine without network:
tar -xzf dqm-ml-models.tar.gz
```

## 3. Run DQM-ML without network

Point both variables at the copy and switch the Hugging Face Hub to
offline mode:

```bash
export HF_HOME=/path/to/dqm-ml-models/huggingface
export TORCH_HOME=/path/to/dqm-ml-models/torch
export HF_HUB_OFFLINE=1

dqm-ml process -p config.yaml
```

- `HF_HUB_OFFLINE=1` makes the Hugging Face libraries read the cache only,
  without trying the network first.
- torchvision needs no such switch: it reads the weights file from
  `$TORCH_HOME/hub/checkpoints/` when it is there.
- A model missing from the cache stops the job: a built-in tokenizer at
  startup, naming the repository and the commit; the `text_embedding` model
  and the image weights at the first batch.

See the Hugging Face documentation on
[environment variables](https://huggingface.co/docs/huggingface_hub/package_reference/environment_variables)
and [the cache](https://huggingface.co/docs/huggingface_hub/guides/manage-cache),
and PyTorch's [`torch.hub` cache](https://pytorch.org/docs/stable/hub.html#where-are-my-downloaded-models-saved).
