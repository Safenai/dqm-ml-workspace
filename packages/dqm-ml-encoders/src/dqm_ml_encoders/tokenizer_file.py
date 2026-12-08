"""Load a Hugging Face ``tokenizer.json`` for the ``text_tokens`` encoder.

The tokenizer is a built-in name (its file downloaded once at a pinned
commit) or the path of a ``tokenizer.json``. Truncation and padding stored
in the file are switched off, and special tokens are never added: the counts
reflect the text, not a model's input format.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from tokenizers import Tokenizer

BUILTIN_TOKENIZERS: dict[str, tuple[str, str, int]] = {
    "bert-base-uncased": ("google-bert/bert-base-uncased", "86b5e0934494bd15c9632b12f734a8a67f723594", 30_522),
    "bert-base-multilingual-cased": (
        "google-bert/bert-base-multilingual-cased",
        "3f076fdb1ab68d5b2880cb87a0886f315b8146f8",
        119_547,
    ),
    "camembert-base": ("almanach/camembert-base", "a75967561c78f2aa81cc41045378d3b4ee25af9e", 32_005),
}
"""Built-in tokenizers: name -> (Hugging Face repository, pinned commit, vocabulary size)."""


def resolve_tokenizer(value: str, owner: str) -> str:
    """Return the local path of a tokenizer: a built-in name (downloaded once) or an existing file.

    Args:
        value: A key of ``BUILTIN_TOKENIZERS``, or the path of a ``tokenizer.json`` file.
        owner: Processor name, for messages.

    Returns:
        The local path of the ``tokenizer.json`` file.

    Raises:
        ValueError: If the value is neither a built-in name nor an existing
            file, or the download fails.
    """
    if value in BUILTIN_TOKENIZERS:
        repository, commit, _ = BUILTIN_TOKENIZERS[value]
        from huggingface_hub import hf_hub_download  # dependency of tokenizers

        try:
            return str(hf_hub_download(repository, "tokenizer.json", revision=commit))
        # Network, cache and hub errors are reported the same way.
        except Exception as exc:  # noqa: BLE001
            raise ValueError(
                f"[{owner}] cannot download the tokenizer '{value}' ({repository} at commit {commit}): {exc}; "
                "a built-in tokenizer is downloaded from the Hugging Face Hub at first use: check the network "
                "access, or give the path of a local tokenizer.json"
            ) from exc
    if Path(value).is_file():
        return value
    raise ValueError(
        f"[{owner}] tokenizer '{value}' is not a built-in tokenizer ({', '.join(BUILTIN_TOKENIZERS)}) nor an "
        "existing file; a built-in name is downloaded at first use, a path must point to a tokenizer.json file"
    )


@dataclass(frozen=True)
class LoadedTokenizer:
    """A tokenizer built from a ``tokenizer.json`` file.

    Attributes:
        tokenizer: The ``tokenizers.Tokenizer`` (truncation and padding off).
        path: The file it was read from.
        vocab_size: Number of token ids, added tokens included (V).
    """

    tokenizer: Any
    path: str
    vocab_size: int

    def encode(self, texts: list[str]) -> list[list[int]]:
        """Return the token ids of each text, without special tokens."""
        return [encoding.ids for encoding in self.tokenizer.encode_batch(texts, add_special_tokens=False)]


def load_tokenizer(path: str, owner: str) -> LoadedTokenizer:
    """Read a ``tokenizer.json`` file and build its tokenizer.

    Args:
        path: Local path of the file.
        owner: Processor name, for messages.

    Returns:
        The tokenizer with its vocabulary size.

    Raises:
        ValueError: If the file cannot be read, or it is not a tokenizer
            file; the message names the path.
    """
    try:
        data = Path(path).read_bytes()
    except OSError as exc:
        raise ValueError(f"[{owner}] cannot read the tokenizer file '{path}': {exc}") from exc
    try:
        tokenizer = Tokenizer.from_str(data.decode("utf-8"))
    except Exception as exc:  # the Rust side raises plain Exception subclasses
        raise ValueError(f"[{owner}] '{path}' is not a tokenizer.json file: {exc}") from exc
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return LoadedTokenizer(
        tokenizer=tokenizer,
        path=path,
        vocab_size=int(tokenizer.get_vocab_size(with_added_tokens=True)),
    )


def flatten_ids(ids: list[list[int]]) -> tuple[np.ndarray, np.ndarray]:
    """Return all token ids of a batch as one int64 array, and the token count per text."""
    lengths = np.fromiter((len(row) for row in ids), dtype=np.int64, count=len(ids))
    flat = np.fromiter((i for row in ids for i in row), dtype=np.int64, count=int(lengths.sum()))
    return flat, lengths
