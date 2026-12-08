import math


def load_data(filepath):
    data = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            label = parts[-1]
            attributes = []
            for val in parts[:-1]:
                val = val.replace(',', '.')
                attributes.append(float(val))
            data.append((attributes, label))
    return data


def euclidean_distance(sample1, sample2):
    distance = 0.0
    for i in range(len(sample1)):
        distance += (sample1[i] - sample2[i]) ** 2
    return math.sqrt(distance)


def get_k_nearest_neighbors(training_data, test_sample, k):
    distances = []
    for train_attrs, train_label in training_data:
        dist = euclidean_distance(test_sample, train_attrs)
        distances.append((dist, train_label))
    distances.sort(key=lambda x: x[0])
    return distances[:k]


def classify(training_data, test_sample, k):
    neighbors = get_k_nearest_neighbors(training_data, test_sample, k)
    vote_counts = {}
    for dist, label in neighbors:
        vote_counts[label] = vote_counts.get(label, 0) + 1
    max_votes = max(vote_counts.values())
    tied_labels = [label for label, count in vote_counts.items() if count == max_votes]
    if len(tied_labels) == 1:
        return tied_labels[0]
    for dist, label in neighbors:
        if label in tied_labels:
            return label


def main():
    training_data = load_data("iris_training.txt")
    test_data = load_data("iris_test.txt")

    num_attributes = len(training_data[0][0])

    k = int(input("Enter the value of k: "))

    correct = 0
    total = len(test_data)
    for test_attrs, true_label in test_data:
        predicted = classify(training_data, test_attrs, k)
        if predicted == true_label:
            correct += 1

    accuracy = (correct / total) * 100.0
    print(f"Correctly classified: {correct} / {total}")
    print(f"Accuracy: {accuracy:.2f}%")

    while True:
        user_input = input("\nEnter attribute values (or 'quit'): ").strip()

        if user_input.lower() in ('quit', 'exit', 'q'):
            break

        try:
            values = user_input.replace(',', '.').split()
            if len(values) != num_attributes:
                print(f"Expected {num_attributes} values, got {len(values)}.")
                continue
            attributes = [float(v) for v in values]
        except ValueError:
            print("Please enter valid numeric values.")
            continue

        predicted = classify(training_data, attributes, k)
        print(f"Predicted class: {predicted}")


if __name__ == "__main__":
    main()