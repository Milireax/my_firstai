import torch.nn as nn

class DigitClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.flat = nn.Flatten()
        self.l1 = nn.Linear(784, 128)
        self.fun = nn.ReLU()
        self.l2 = nn.Linear(128, 10)

    def forward(self, input):
        s = self.flat(input)
        m = self.l1(s)
        n = self.fun(m)
        output = self.l2(n)
        return output



