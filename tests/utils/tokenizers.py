"""Small Hugging Face tokenizers written to ``tokenizer.json`` files for tests.

Built from fixed vocabularies (no training), so the token ids are known:

- :func:`write_wordpiece`: lower-casing, whitespace and punctuation
  pre-tokenizer, WordPiece with ``[UNK]`` and BERT-style ``[CLS]`` / ``[SEP]``
  post-processing, truncation to 4 tokens and padding stored in the file;
- :func:`write_byte_level_bpe`: byte-level BPE without an unknown token.
"""

from pathlib import Path

from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, processors

WORDPIECE_VOCAB = [
    "[PAD]",
    "[UNK]",
    "[CLS]",
    "[SEP]",
    "the",
    "cat",
    "dog",
    "sat",
    "on",
    "mat",
    "a",
    "##s",
    ".",
    "ran",
    "big",
]
"""WordPiece vocabulary: id = position."""


def wordpiece_id(token: str) -> int:
    """Return the id of a WordPiece token."""
    return WORDPIECE_VOCAB.index(token)


def write_wordpiece(path: Path, truncate: bool = True) -> Path:
    """Write the WordPiece tokenizer to ``path`` and return the path."""
    vocab = {token: i for i, token in enumerate(WORDPIECE_VOCAB)}
    tokenizer = Tokenizer(models.WordPiece(vocab=vocab, unk_token="[UNK]"))
    tokenizer.normalizer = normalizers.Lowercase()
    tokenizer.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tokenizer.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", vocab["[CLS]"]), ("[SEP]", vocab["[SEP]"])]
    )
    tokenizer.add_special_tokens(["[PAD]", "[UNK]", "[CLS]", "[SEP]"])
    if truncate:
        tokenizer.enable_truncation(max_length=4)
        tokenizer.enable_padding(length=8, pad_id=vocab["[PAD]"], pad_token="[PAD]")
    tokenizer.save(str(path))
    return path


def write_byte_level_bpe(path: Path) -> Path:
    """Write a byte-level BPE tokenizer (256 byte tokens, a few merges, no unknown token)."""
    alphabet = pre_tokenizers.ByteLevel.alphabet()
    vocab = {token: i for i, token in enumerate(sorted(alphabet))}
    merges = [("t", "h"), ("th", "e"), ("Ġ", "c"), ("Ġc", "a"), ("Ġca", "t")]
    for left, right in merges:
        vocab[left + right] = len(vocab)
    tokenizer = Tokenizer(models.BPE(vocab=vocab, merges=merges))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.save(str(path))
    return path
