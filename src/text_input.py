"""Word-level preprocessing shared by training and inference."""

from dataclasses import dataclass

import torch
from torch.nn.utils.rnn import pad_sequence

PAD_ID = 0
UNK_ID = 1
MAX_LENGTH = 64
TOKENIZER = {"type": "whitespace", "casefold": True}


def tokenize(text, config):
    if config["type"] != "whitespace":
        raise ValueError("Unsupported tokenizer type")
    return (text.casefold() if config["casefold"] else text).split()


@dataclass
class TextEncoder:
    vocabulary: dict[str, int]
    max_length: int
    tokenizer: dict

    @classmethod
    def fit(cls, training_texts):
        words = {word for text in training_texts for word in tokenize(text, TOKENIZER)}
        vocabulary = {"<PAD>": PAD_ID, "<UNK>": UNK_ID}
        vocabulary.update({word: index for index, word in enumerate(sorted(words), 2)})
        return cls(vocabulary, MAX_LENGTH, TOKENIZER.copy())

    def encode(self, text):
        words = tokenize(text, self.tokenizer)[:self.max_length]
        ids = [self.vocabulary.get(word, UNK_ID) for word in words]
        return torch.tensor(ids or [UNK_ID], dtype=torch.long)

    def encode_split(self, split):
        return [(self.encode(row["text"]), row["label"]) for row in split]


def collate_texts(batch):
    sequences, labels = zip(*batch)
    lengths = torch.tensor([len(sequence) for sequence in sequences])
    tokens = pad_sequence(sequences, batch_first=True, padding_value=PAD_ID)
    return tokens, lengths, torch.tensor(labels, dtype=torch.long)
