import torch.nn as nn

class DigitClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.flat = nn.Flatten()
        self.conv1 = nn.Conv2d(1, 16, 3, padding=1)
        self.pool = nn.MaxPool2d(2,2)
        self.fun = nn.ReLU()
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.fc1 = nn.Linear(32 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 10)

    def forward(self, input):
        x = self.pool(self.fun(self.conv1(input)))
        x = self.pool(self.fun(self.conv2(x)))
        x = self.flat(x)
        x = self.fun(self.fc1(x))
        x = self.fun(self.fc2(x))
        output = self.fc3(x)
        return output