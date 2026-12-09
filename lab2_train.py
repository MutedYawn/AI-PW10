import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import time

from lab1_data import train_dataset, test_dataset

batch_size = 64

train_loader = torch.utils.data.DataLoader(
    train_dataset,
    batch_size=batch_size,
    shuffle=True
)

# Виправлено: передаємо test_dataset замість train_dataset
test_loader = torch.utils.data.DataLoader(
    test_dataset,
    batch_size=batch_size,
    shuffle=False
)


class SimpleNet(nn.Module):
    def __init__(self):
        super(SimpleNet, self).__init__()
        self.fc1 = nn.Linear(784, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, 64)
        self.fc4 = nn.Linear(64, 10)

    def forward(self, x):
        x = x.view(-1, 784)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        x = self.fc4(x)
    
        return x


model = SimpleNet()
criterion = nn.CrossEntropyLoss()

# Виправлено: lr=0.001 замість 0.9, щоб модель стабільно навчалася
optimizer = optim.Adam(model.parameters(), lr=0.001)

num_epochs = 10
start_time = time.time()  # Засікаємо час початку навчання

for epoch in range(num_epochs):
    model.train()
    correct = 0
    total = 0

    for batch_idx, (images, labels) in enumerate(train_loader):
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    train_accuracy = 100 * correct / total
    print(f"Епоха {epoch + 1}/{num_epochs} — Точність на навчанні: {train_accuracy:.2f}%")

elapsed_time = time.time() - start_time
print(f"\nНавчання завершено за {elapsed_time:.2f} сек.")

# Оцінка точності на тестових даних
model.eval()
correct = 0
total = 0

with torch.no_grad():
    for images, labels in test_loader:
        outputs = model(images)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

test_accuracy = 100 * correct / total
print(f"Точність моделі на тестових даних: {test_accuracy:.2f}%")

# Зберігаємо навчені ваги моделі у файл
torch.save(model.state_dict(), 'mnist_model.pth')
print("Модель успішно збережено у файл 'mnist_model.pth'")