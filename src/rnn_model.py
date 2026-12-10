import torch
import torch.nn as nn

class DigitRNN(nn.Module):
    """Image as a sequence: 28 timesteps, 28 features per step. BiLSTM by default."""
    def __init__(self, hidden=128, num_layers=2, bidirectional=True, dropout=0.3,
                 dropout_head=0.4, num_classes=10, seq_mode='row'):
        super().__init__()
        self.seq_mode = seq_mode
        self.rnn = nn.LSTM(input_size=28, hidden_size=hidden, num_layers=num_layers,
                           batch_first=True, bidirectional=bidirectional,
                           dropout=dropout if num_layers > 1 else 0.0)
        feat = hidden * (2 if bidirectional else 1)
        self.head = nn.Sequential(nn.Dropout(dropout_head), nn.Linear(feat, num_classes))

    def forward(self, x):
        if x.dim() == 4:
            x = x.squeeze(1)                       # [B,1,28,28] -> [B,28,28]
        if self.seq_mode == 'column':
            x = x.transpose(1, 2)                  # read bottom-up instead of top-down
        out, _ = self.rnn(x)                       # [B, T, feat]
        return self.head(out[:, -1, :])            # last timestep = full image seen
