"""Vocabulary: converts words to numbers (for the model) and numbers back to words."""

import re
from collections import Counter

# Special tokens
PAD = "<pad>"      # fills short captions so a batch has equal length
START = "<start>"  # marks the beginning of a caption
END = "<end>"      # marks the end of a caption
UNK = "<unk>"      # stands for rare or unknown words


def clean_caption(text):
    """Lowercase, keep letters only, and split into a list of words."""
    text = text.lower()
    text = re.sub(r"[^a-z ]", " ", text)
    # drop stray single letters (like the "s" from "man's"), but keep the word "a"
    return [w for w in text.split() if len(w) > 1 or w == "a"]


class Vocabulary:
    def __init__(self, itos):
        self.itos = list(itos)                                  # index -> word
        self.stoi = {w: i for i, w in enumerate(self.itos)}     # word -> index
        self.pad_idx = self.stoi[PAD]
        self.start_idx = self.stoi[START]
        self.end_idx = self.stoi[END]
        self.unk_idx = self.stoi[UNK]

    @classmethod
    def build(cls, token_lists, min_freq):
        """Count every word and keep the ones that appear at least min_freq times."""
        counts = Counter(word for tokens in token_lists for word in tokens)
        words = sorted(w for w, c in counts.items() if c >= min_freq)
        return cls([PAD, START, END, UNK] + words)

    def __len__(self):
        return len(self.itos)

    def encode(self, tokens):
        """['a', 'dog'] -> [<start>, id(a), id(dog), <end>]"""
        ids = [self.stoi.get(word, self.unk_idx) for word in tokens]
        return [self.start_idx] + ids + [self.end_idx]

    def decode(self, indices):
        """Turn a list of word numbers back into a sentence."""
        words = []
        for i in indices:
            if i == self.end_idx:
                break
            if i in (self.pad_idx, self.start_idx, self.unk_idx):
                continue
            words.append(self.itos[i])
        return " ".join(words)