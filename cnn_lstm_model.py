import torch
from torch import nn


class CNNLSTMModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv1d(174, 32, kernel_size=3, padding=1)
        self.lstm = nn.LSTM(input_size=32, hidden_size=32, batch_first=True)
        self.classifier = nn.Linear(32, 8)

    def forward(self, x):
        features = torch.relu(self.conv(x))
        sequence = features.transpose(1, 2)
        _, (hidden, _) = self.lstm(sequence)
        return self.classifier(hidden[-1])
