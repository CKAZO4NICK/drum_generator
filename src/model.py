import torch
import torch.nn as nn

class DrumGenerator(nn.Module):
    # Додаємо output_dim=5 для п'яти базових груп барабанів
    def __init__(self, input_dim=128, hidden_dim=256, num_layers=2, output_dim=5):
        super(DrumGenerator, self).__init__()
        
        self.lstm = nn.LSTM(
            input_dim, 
            hidden_dim, 
            num_layers=num_layers,
            batch_first=True, 
            bidirectional=True
        )
        
        self.fc1 = nn.Linear(hidden_dim * 2, 128)
        self.dropout = nn.Dropout(0.4)
        self.fc2 = nn.Linear(128, output_dim) # Вихід тепер [batch, seq, 5]

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        out = self.dropout(lstm_out)
        out = torch.relu(self.fc1(out))
        logits = self.fc2(out)
        return logits