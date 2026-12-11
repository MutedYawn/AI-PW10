import os
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from lab3_test import model, load_image


def test_all_digits(images_dir="."):
    correct = 0
    total = 0

    fig, axes = plt.subplots(2, 5, figsize=(12, 5))
    axes = axes.flatten()

    print(f"{'Файл':<16} {'Очікувано':<11} {'Передбачено':<13} {'Впевненість':<13} {'Статус'}")
    print("-" * 66)

    for digit in range(10):
        filename = f"my_digit{digit}.png"
        image_path = os.path.join(images_dir, filename)

        if not os.path.exists(image_path):
            print(f"{filename:<16} Файл не знайдено!")
            axes[digit].axis("off")
            continue

        img_tensor, _ = load_image(image_path)

        with torch.no_grad():
            outputs = model(img_tensor)
            probabilities = F.softmax(outputs, dim=1)
            predicted_digit = torch.argmax(probabilities, dim=1).item()
            confidence = probabilities[0][predicted_digit].item() * 100

        is_correct = predicted_digit == digit
        total += 1
        if is_correct:
            correct += 1

        status = "OK" if is_correct else "ПОМИЛКА"
        print(f"{filename:<16} {digit:<11} {predicted_digit:<13} {confidence:>6.2f}%       {status}")

        transformed_img = img_tensor.squeeze().numpy()
        ax = axes[digit]
        ax.imshow(transformed_img, cmap="gray")
        ax.set_title(
            f"Оригінал: {digit} | Прогноз: {predicted_digit}\n({confidence:.1f}%)",
            color="green" if is_correct else "red",
            fontsize=10
        )
        ax.axis("off")

    accuracy = (correct / total * 100) if total > 0 else 0.0
    print("-" * 66)
    print(f"Правильно розпізнано: {correct}/{total} ({accuracy:.2f}%)")

    fig.suptitle(
        f"Тестування всіх цифр — Загальна точність: {correct}/{total} ({accuracy:.2f}%)",
        fontsize=13,
        fontweight="bold"
    )
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    test_all_digits()