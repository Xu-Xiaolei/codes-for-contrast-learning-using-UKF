import torch
import torch.nn as nn
import torch.nn.functional as F

class CoT(nn.Module):
    def __init__(self, d_model=32, nhead=4, num_encoder_layers=3, dim_feedforward=128, dropout=0.2):
        super(CoT, self).__init__()
        # Transformer Encoder
        self.d_model = d_model
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward, dropout=dropout)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)
        self.dropout = nn.Dropout(0.5)
        # Linear layers for regression
        self.fc1 = nn.Linear(d_model * d_model, 64)  # Flattened size of (32, 32) tensor
        self.fc2 = nn.Linear(64, 1)
        self.fc3 = nn.Linear(32, 1)
        self.pool=nn.AdaptiveAvgPool1d(1)

    def forward(self, x):
        # Reshape input
        x = x.view(x.size(0), self.d_model, self.d_model)  # (64, 1, 1024) -> (64, 32, 32)
        
        # Permute dimensions to match Transformer expected input shape (seq_len, batch, d_model)
        # x = x.permute(2, 0, 1)  # (32, 64, 32)
        x = x.permute(1, 0, 2)  # (32, 64, 32)
        
        # Apply Transformer Encoder
        x = self.transformer_encoder(x)  # (32, 64, 32)
        
        # Permute back to (batch, seq_len, d_model)
        x = x.permute(1, 2, 0)  # (64, 32, 32)
        x=self.pool(x)
        x = x.reshape(x.size(0), -1)
        x=self.fc3(x)

        # x = x.reshape(x.size(0), -1)
        # x = self.dropout(x)
        # x = F.relu(self.fc1(x))
        # x = self.fc2(x)
        
        return x


if __name__ == '__main__':
    model = CoT()
    X = torch.randn(64, 1, 1024)
    Y = model(X)
    print(Y.shape)  # Expected output: torch.Size([64, 1])