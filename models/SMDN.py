import torch
from torch import nn
import torch.nn.functional as F

class SMDN(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, kernel_size, cnn_output_size, dropout_rate=0.5):
        super(SMDN, self).__init__()
        
        # LSTM Branch
        self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size, num_layers=num_layers, batch_first=True)
        self.lstm_dropout = nn.Dropout(dropout_rate)
        
        # CNN Branch
        self.conv1 = nn.Conv1d(in_channels=1, out_channels=4, kernel_size=kernel_size, padding=kernel_size//2)
        self.conv2 = nn.Conv1d(in_channels=4, out_channels=cnn_output_size, kernel_size=kernel_size, padding=kernel_size//2)
        self.cnn_dropout = nn.Dropout(dropout_rate)
        self.pool = nn.AdaptiveAvgPool1d(1)
        
        # Concatenate Dropout
        self.concat_dropout = nn.Dropout(dropout_rate)
        
        # Fully Connected Layer
        lstm_output_size = hidden_size
        self.fc = nn.Linear(1 + cnn_output_size, 1)
        self.pool2=nn.AdaptiveAvgPool1d(1)
    
    def forward(self, x):
        batch_size = x.size(0)
        
        # LSTM Branch
        lstm_input = x.squeeze(1)
        lstm_out, _ = self.lstm(lstm_input)
        # lstm_out = lstm_out[:, -1, :]  # Get the last time step output
        lstm_out = self.lstm_dropout(lstm_out)
        lstm_out = self.pool2(lstm_out)
        
        # CNN Branch
        cnn_input = x
        cnn_out = torch.relu(self.conv1(cnn_input))
        cnn_out = torch.relu(self.conv2(cnn_out))
        cnn_out = self.pool(cnn_out).view(batch_size, -1)
        cnn_out = self.cnn_dropout(cnn_out)
        
        # Concatenate LSTM and CNN outputs
        combined = torch.cat((lstm_out, cnn_out), dim=1)
        combined = self.concat_dropout(combined)
        
        # Fully Connected Layer
        output = self.fc(combined)
        output = F.relu(output)
        
        return output

if __name__ == '__main__':
    model = SMDN(1024,32,2,3,16,0.2)
    X = torch.randn(64,1,1024)
    Y= model(X)
    print(Y.shape)