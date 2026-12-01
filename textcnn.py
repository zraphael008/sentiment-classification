"""字符 TextCNN：嵌入 → 多窗口卷积 → 最大池化 → 分类。"""
from collections import Counter

import torch
from torch import nn


def build_vocab(texts, max_vocab=8000, min_freq=2):
    counts = Counter(char for text in texts for char in text.lower())
    chars = sorted((c for c, n in counts.items() if n >= min_freq), key=lambda c: (-counts[c], c))
    return {"<PAD>": 0, "<UNK>": 1, **{c: i + 2 for i, c in enumerate(chars[:max_vocab - 2])}}


def encode(texts, vocab, max_length):
    ids = torch.zeros((len(texts), max_length), dtype=torch.long)
    lengths = torch.zeros(len(texts), dtype=torch.long)
    for i, text in enumerate(texts):
        chars = text.lower()[:max_length]
        if not chars:
            raise ValueError("Empty text is not supported")
        lengths[i] = len(chars)
        ids[i, :len(chars)] = torch.tensor([vocab.get(char, 1) for char in chars])
    return ids, lengths


class TextCNN(nn.Module):
    def __init__(self, vocab_size, config):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, config["embedding_dim"], padding_idx=0)
        self.convs = nn.ModuleList([nn.Conv1d(config["embedding_dim"], config["channels"], kernel)
                                   for kernel in config["kernel_sizes"]])
        self.dropout = nn.Dropout(config["dropout"])
        self.classifier = nn.Linear(config["channels"] * len(config["kernel_sizes"]), 2)

    def forward(self, ids, lengths):
        embedded = self.embedding(ids).transpose(1, 2)  # [batch, embedding_dim, length]
        pooled = []
        for conv in self.convs:
            features = torch.relu(conv(embedded))
            kernel = conv.kernel_size[0]
            # 只池化有效窗口；短于卷积核的评论保留首个零填充窗口。
            valid_count = (lengths - kernel + 1).clamp(min=1)
            positions = torch.arange(features.shape[2], device=ids.device)[None, :]
            features = features.masked_fill(~(positions < valid_count[:, None])[:, None, :],
                                            torch.finfo(features.dtype).min)
            pooled.append(features.amax(dim=2))
        return self.classifier(self.dropout(torch.cat(pooled, dim=1)))
