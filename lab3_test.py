import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image, ImageOps
import matplotlib.pyplot as plt


# 1. Визначення архітектури моделі (має бути 1-в-1 як у lab2_train.py)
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


# 2. Створюємо порожню модель і завантажуємо туди навчені ваги
model = SimpleNet()
model.load_state_dict(torch.load('mnist_model.pth', map_location=torch.device('cpu')))

# 3. Переводимо модель у режим оцінки (тестування)
model.eval()


def load_image(image_path):
    raw_img = Image.open(image_path)  # Зберігаємо реальний оригінал для виводу на екран
    
    img = raw_img.convert('L')  # У відтінки сірого (1 канал кольору замість RGB)
    img = img.resize((28, 28), Image.Resampling.LANCZOS)  # Стискаємо до 28x28 пікселів
    img = ImageOps.invert(img)  # Інвертуємо кольори: біла цифра на чорному фоні

    # Трансформація як у lab1_data.py
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    img_tensor = transform(img)
    img_tensor = img_tensor.unsqueeze(0)  # Додаємо розмір батчу: [1, 28, 28] -> [1, 1, 28, 28]
    return img_tensor, raw_img


def predict(image_path):
    img_tensor, original_img = load_image(image_path)
    
    with torch.no_grad():
        outputs = model(img_tensor)
        probabilities = F.softmax(outputs, dim=1)
        predicted_digit = torch.argmax(probabilities, dim=1).item()
        confidence = probabilities[0][predicted_digit].item() * 100

        print(f"Передбачена цифра: {predicted_digit} ({confidence:.2f}%)\n")

    # Готуємо перетворену картинку для малювання (прибираємо зайві розмірності до 28x28)
    transformed_img = img_tensor.squeeze().numpy()

    # Малюємо два зображення поруч
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))

    axes[0].imshow(original_img, cmap='gray')
    axes[0].set_title("Оригінальна картинка")
    axes[0].axis('off')

    axes[1].imshow(transformed_img, cmap='gray')
    axes[1].set_title("Після трансформації (28x28)")
    axes[1].axis('off')

    fig.suptitle(
        f"Відповідь нейромережі: {predicted_digit} (впевненість: {confidence:.2f}%)",
        fontsize=13,
        fontweight='bold'
    )
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    predict("digit3.png")