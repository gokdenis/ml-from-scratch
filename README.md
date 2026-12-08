# ML from Scratch

Classic machine learning algorithms implemented in plain Python, with no NumPy, scikit-learn or other ML libraries. Each one is trained and tested on the Iris dataset, so the focus stays on how the algorithm works rather than on the data.

| Algorithm | Task | Result on the 30-sample test split |
|---|---|---|
| [k-Nearest Neighbors](knn/) | 3-class species classification | 29/30 correct (96.67%) with k = 3 |
| [Perceptron (delta rule)](perceptron/) | Binary: Iris-setosa vs. the other two species | 30/30 correct (100%) |

## Running

Both programs use only the Python 3 standard library. Run each one from inside its own folder so it can find its data files:

```bash
git clone https://github.com/gokdenis/ml-from-scratch
cd ml-from-scratch/knn          # or: cd ml-from-scratch/perceptron
python main.py
```

Each program reports its test accuracy, then lets you type your own flower measurements (sepal length, sepal width, petal length, petal width) to get a prediction.

## Data

Both folders contain a 120-sample training split and a 30-sample test split of the [UCI Iris dataset](https://archive.ics.uci.edu/dataset/53/iris), with comma decimal separators.
