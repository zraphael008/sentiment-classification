"""字符 BiLSTM：按真实长度打包，拼接前向与反向的最终隐藏状态。"""
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence


class BiLSTM(nn.Module):
    def __init__(self, vocab_size, config):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, config["embedding_dim"], padding_idx=0)
        self.lstm = nn.LSTM(config["embedding_dim"], config["hidden_size"],
                            num_layers=1, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(config["dropout"])
        self.classifier = nn.Linear(config["hidden_size"] * 2, 2)

    def forward(self, ids, lengths):
        packed = pack_padded_sequence(self.embedding(ids), lengths.detach().cpu(),
                                      batch_first=True, enforce_sorted=False)
        _, (hidden, _) = self.lstm(packed)
        final = torch.cat([hidden[-2], hidden[-1]], dim=1)
        return self.classifier(self.dropout(final))
