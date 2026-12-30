from torchvision import datasets
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
from brain import DigitClassifier
import torch
import torch.nn as nn

PATH = './ai_model.pth'

training_data = datasets.MNIST(
    root="./data", 
    train=True,
    transform=transforms.ToTensor()
    )

testing_data = datasets.MNIST(
    root="./data",
    train=False,
    transform=transforms.ToTensor()
    )

train_loader = DataLoader(training_data, batch_size = 64, shuffle=True)

test_loader = DataLoader(testing_data, batch_size = 64, shuffle= False)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = DigitClassifier()
try:
    model.load_state_dict(torch.load(PATH, weights_only=True))
    print("Find weights, continue train")
except:
    print("cant load weights")
model.to(device)
learning_rate = 0.001
batch_size = 64
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
loss_fn = nn.CrossEntropyLoss()

for epoch in range(10):
    running_loss = 0.0
    for i, data in enumerate(train_loader, 0):
        inputs, labels = data
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()

        outputs = model(inputs)
        loss = loss_fn(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        if i % 99 == 0:
            print(f"[{epoch + 1}, {i + 1:5d}] loss:{running_loss / 100:.3f}")
            running_loss = 0.0

print("Finished Training")
model.eval()
print("Model switch from train to eval")
total = 0
correct = 0

with torch.no_grad():
    for data in test_loader:
        images, labels = data
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
print(f'Accuracy of the network on the 10000 test images: {100 * correct / total:.2f} %')
torch.save(model.state_dict(), PATH)
print("Model saved")
