# Decision tree against neural network

Two ways of doing AI on the same problem: recognising the species of an iris flower from four measurements. I wrote both algorithms from scratch in Python with NumPy, without a ready-made library such as scikit-learn, to understand how they work. University project, second year.

## Results

Averages over five repetitions of 10-fold cross-validation:

| | Decision tree | Neural network |
| --- | --- | --- |
| Accuracy | 95.3% | 96.3% |
| Training time | 5.08 ms | 91.4 ms |
| Size | 4.2 rules | 67 weights |
| Explains its answers | Yes | No |

The accuracy is almost the same. The network copes better with noisy measurements, while the tree trains about 18 times faster and shows why it gave each answer. For this small, clean problem I would choose the tree.

![Accuracy as noise is added](images/noise.png)

![Accuracy with fewer training flowers](images/training-size.png)

## The network

![Network with 4 inputs, 8 hidden neurons and 3 outputs](images/network.png)

## Run it

```
pip install numpy
cd decision-tree      # or neural-network
python main.py
python experiments.py
```

Data: the Iris dataset from the UCI Machine Learning Repository (Fisher, 1936).
