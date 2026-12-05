"""The decoder: an LSTM that writes a caption one word at a time (Show and Tell style).

Idea: the image feature is fed to the LSTM as its very first input,
then the LSTM gets <start> and predicts word 1, gets word 1 and predicts word 2, and so on."""

import torch
from torch import nn


class CaptionDecoder(nn.Module):
    def __init__(self, vocab_size, feature_size=2048, embed_size=256,
                 hidden_size=512, dropout=0.5):
        super().__init__()
        # shrinks the 2048 image numbers to the same size as a word vector
        self.feature_proj = nn.Linear(feature_size, embed_size)
        # a table that gives every word its own learnable vector
        self.embedding = nn.Embedding(vocab_size, embed_size)
        # the LSTM: the part that remembers what has been written so far
        self.lstm = nn.LSTM(embed_size, hidden_size, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        # turns the LSTM output into a score for every word in the vocabulary
        self.output = nn.Linear(hidden_size, vocab_size)

    def forward(self, features, captions):
        """Used during training.
        features: (batch, 2048)   captions: (batch, length) word numbers
        Returns scores of shape (batch, length, vocab_size)."""
        image_input = self.feature_proj(features).unsqueeze(1)    # (batch, 1, embed)
        word_input = self.embedding(captions[:, :-1])             # every word except the last
        inputs = torch.cat([image_input, word_input], dim=1)      # image first, then the words
        hidden, _ = self.lstm(inputs)
        return self.output(self.dropout(hidden))

    @torch.no_grad()
    def generate(self, feature, start_idx, end_idx, max_len=30):
        """Write a caption for one image (greedy: always pick the most likely next word).
        feature: tensor of 2048 numbers. Returns a list of word numbers."""
        self.eval()
        # feed the image to the LSTM first
        image_input = self.feature_proj(feature).view(1, 1, -1)
        _, state = self.lstm(image_input)

        token = torch.tensor([[start_idx]], device=feature.device)
        result = []
        for _ in range(max_len):
            hidden, state = self.lstm(self.embedding(token), state)
            scores = self.output(hidden.squeeze(1))
            token = scores.argmax(dim=1, keepdim=True)   # best next word
            if token.item() == end_idx:
                break
            result.append(token.item())
        return result