# Iris Perceptron Classifier — From Scratch

A single-layer **Perceptron** implemented from scratch in Python using the **delta learning algorithm**, trained to classify Iris-setosa flowers from the other two species.

## What It Does

- Trains a perceptron on the Iris dataset using the delta (perceptron) learning rule
- Reports how many epochs it took to converge
- Tests the trained model on unseen data and reports accuracy
- Lets the user input custom flower measurements and predicts the species interactively

## Example Output

```
Enter number of epochs: 100
Converged at epoch 42
Correctly classified: 30/30
Accuracy: 100.00%

Enter 4 attribute values separated by spaces (or 'q' to quit): 5.1 3.5 1.4 0.2
Net value: 1.843
Classification: Iris-setosa
```

## Dataset

The [Iris dataset](https://archive.ics.uci.edu/dataset/53/iris) contains 150 samples across 3 species. This perceptron solves a **binary classification** problem:
- **1** → Iris-setosa
- **0** → Iris-versicolor or Iris-virginica

## How to Run

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/iris-perceptron-classifier
cd iris-perceptron-classifier

# Run (no dependencies needed — uses only Python standard library)
python main.py
```

> Make sure to run the script from inside the project folder so it can find the `.txt` data files.

## How It Works

1. **Initialization** — Weights and threshold are randomly initialized between -1 and 1
2. **Training (Delta Rule)** — For each misclassified sample, weights are updated:
   - `w = w + learning_rate × error × input`
   - `threshold = threshold - learning_rate × error`
3. **Early stopping** — Training halts as soon as a full epoch passes with zero errors
4. **Classification** — Output is 1 if `net ≥ threshold`, else 0

## What I Learned

- How a perceptron learns using the delta rule
- The relationship between weights, threshold, and the decision boundary
- Why perceptrons can only solve linearly separable problems
- Implementing a neural network building block from scratch without any libraries

## Requirements

- Python 3.x
- No third-party libraries required