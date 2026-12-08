import random


class Perceptron:
    def __init__(self, num_inputs, learning_rate):
        self.learning_rate = learning_rate
        random.seed(1)
        self.weights = [random.random() * 2 - 1 for _ in range(num_inputs)]
        self.threshold = random.random() * 2 - 1

    def net(self, inputs):
        return sum(w * x for w, x in zip(self.weights, inputs))

    def output(self, inputs):
        return 1 if self.net(inputs) >= self.threshold else 0

    def train(self, data, labels, epochs):
        for epoch in range(epochs):
            errors = 0
            for i in range(len(data)):
                y = self.output(data[i])
                error = labels[i] - y
                if error != 0:
                    errors += 1
                    for j in range(len(self.weights)):
                        self.weights[j] += self.learning_rate * error * data[i][j]
                    self.threshold -= self.learning_rate * error
            if errors == 0:
                print(f"Converged at epoch {epoch + 1}")
                break


def load_data(filename):
    data = []
    labels = []
    with open(filename, "r") as f:
        for line in f:
            if line.strip() == "":
                continue
            parts = line.strip().split()
            attrs = [float(p.replace(",", ".")) for p in parts[:-1]]
            label = 1 if parts[-1].strip() == "Iris-setosa" else 0
            data.append(attrs)
            labels.append(label)
    return data, labels


def main():
    train_data, train_labels = load_data("iris_training.txt")
    test_data, test_labels = load_data("iris_test.txt")

    num_attrs = len(train_data[0])
    epochs = int(input("Enter number of epochs: "))
    perceptron = Perceptron(num_attrs, 0.1)
    perceptron.train(train_data, train_labels, epochs)

    correct = sum(1 for i in range(len(test_data)) if perceptron.output(test_data[i]) == test_labels[i])
    total = len(test_data)
    print(f"Correctly classified: {correct}/{total}")
    print(f"Accuracy: {correct / total * 100:.2f}%")

    while True:
        user_input = input(f"Enter {num_attrs} attribute values separated by spaces (or 'q' to quit): ")
        if user_input.strip().lower() == "q":
            break
        try:
            parts = user_input.strip().split()
            sample = [float(p.replace(",", ".")) for p in parts]
            result = perceptron.output(sample)
            print(f"Net value: {perceptron.net(sample)}")
            print(f"Classification: {'Iris-setosa' if result == 1 else 'Not Iris-setosa'}")
        except Exception:
            print("Invalid input. Please try again.")


if __name__ == "__main__":
    main()