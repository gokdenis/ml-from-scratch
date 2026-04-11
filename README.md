# Iris Flower Classifier — k-NN from Scratch

A k-Nearest Neighbors (k-NN) classifier implemented **from scratch in Python**, without any machine learning libraries. Trained and tested on the classic Iris dataset to classify flower species based on petal and sepal measurements.

## What It Does

- Loads training and test data from `.txt` files
- Asks the user for a value of **k**
- Classifies all test samples and reports accuracy
- Lets the user input custom flower measurements and predicts the species interactively

## Example Output

```
Enter the value of k: 3
Correctly classified: 29 / 30
Accuracy: 96.67%

Enter attribute values (or 'quit'): 5.1 3.5 1.4 0.2
Predicted class: Iris-setosa
```

## Dataset

The [Iris dataset](https://archive.ics.uci.edu/dataset/53/iris) contains 150 samples across 3 species:
- **Iris-setosa**
- **Iris-versicolor**
- **Iris-virginica**

Each sample has 4 numeric attributes: sepal length, sepal width, petal length, petal width.

## How to Run

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/iris-knn-classifier
cd iris-knn-classifier

# Run (no dependencies needed — uses only Python standard library)
python main.py
```

> Make sure to run the script from inside the project folder so it can find the `.txt` data files.

## How It Works

1. **Distance Calculation** — Euclidean distance between two data points
2. **k-NN Search** — Finds the k closest training samples to the input
3. **Voting** — Assigns the most common class among the k neighbors
4. **Tie-breaking** — In case of a tie, the nearest neighbor's class wins

## What I Learned

- Implementing a machine learning algorithm from scratch without libraries
- How the choice of k affects classification accuracy
- Reading and parsing structured data files in Python
- Building an interactive command-line interface

## Requirements

- Python 3.x
- No third-party libraries required