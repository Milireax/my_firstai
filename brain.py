import torch
from torchvision import datasets
import torchvision.transforms as transforms
import torch.nn as nn
import torch.nn.functional as F

x = torch.randn(64, 1 ,28, 28)

class DigitClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.flat = nn.Flatten()
        self.l1 = nn.Linear(784, 128)
        self.fun = nn.ReLU()
        self.l2 = nn.Linear(128, 10)

    def forward(self, input):
        s = self.Flat(input)
        print(f"s.shape: , s.size: {s.size()}")
        m = self.l1(s)
        print(f"m.shape: , m.size: {m.size()}")
        n = self.Fun(m)
        print(f"n.shape: , n.size: {n.size()}")
        output = self.l2(n)
        return output

n = DigitClassifier()
print(n(x).size())


