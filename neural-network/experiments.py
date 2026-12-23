# experiments.py
# Experiments for the connectionist AI project (Multi-Layer Perceptron).
# The symbolic project runs the same cross-validation, noise and data
# experiments with the same folds and seeds, so the two can be compared fairly.
#
#   1. Hyperparameter tuning with cross-validation: hidden neurons,
#      learning rate and number of epochs (accuracy and training time)
#   2. Cross-validation results of the final network
#   3. Pre-processing test: the same network WITHOUT standardisation
#   4. Random starting weights: the same network with 20 different seeds
#   5. Noise test: how the accuracy drops when the measurements are noisy
#   6. Data test: how the accuracy changes with less training data
#
# Run with:   python experiments.py      (takes about a minute)

import time

import numpy as np

from load_data import load_iris, stratified_split, stratified_folds, fold_split, add_noise, subsample
from mlp import standardise_fit, standardise, create_network, count_weights, train, predict
from metrics import accuracy

REPEATS = 5   # cross-validation is repeated 5 times with different folds
K = 10        # 10-fold cross-validation

# Final settings of the network
N_HIDDEN = 8
LEARNING_RATE = 0.1
N_EPOCHS = 1000

X, y = load_iris()


def train_and_test(X_train, y_train, X_test, y_test, n_hidden, learning_rate, n_epochs, seed, use_standardisation=True):
    """Train one network and return its test accuracy and its training time."""
    if use_standardisation == True:
        mean, std = standardise_fit(X_train)
        X_train = standardise(X_train, mean, std)
        X_test = standardise(X_test, mean, std)

    network = create_network(4, n_hidden, 3, seed)

    start = time.perf_counter()
    train(network, X_train, y_train, n_epochs, learning_rate)
    training_time = time.perf_counter() - start

    predictions = predict(network, X_test)
    return accuracy(y_test, predictions), training_time


def cross_validate(n_hidden, learning_rate, n_epochs, use_standardisation=True):
    """Run REPEATS x 10-fold cross-validation and return the lists of results."""
    accuracies = []
    training_times = []

    for repeat in range(REPEATS):
        folds = stratified_folds(y, K, seed=repeat)

        for i in range(K):
            train_positions, test_positions = fold_split(folds, i)
            seed = repeat * 10 + i  # a different starting point for each network

            acc, training_time = train_and_test(X[train_positions], y[train_positions],
                                                X[test_positions], y[test_positions],
                                                n_hidden, learning_rate, n_epochs, seed,
                                                use_standardisation)
            accuracies.append(acc)
            training_times.append(training_time)

    return accuracies, training_times


# ---------------------------------------------------------------
# Experiment 1: hyperparameter tuning
# ---------------------------------------------------------------
print("Experiment 1: hyperparameter tuning with", REPEATS, "x", K, "-fold cross-validation")

print()
print("a) Hidden neurons (learning rate 0.1, 1000 epochs)")
for n_hidden in [1, 2, 4, 8, 16, 32]:
    accuracies, training_times = cross_validate(n_hidden, 0.1, 1000)
    n_weights = count_weights(create_network(4, n_hidden, 3, 0))
    print("Hidden neurons", n_hidden,
          "  weights", n_weights,
          "  mean accuracy", round(np.mean(accuracies) * 100, 1), "%",
          "  mean training time", round(np.mean(training_times) * 1000, 1), "ms")

print()
print("b) Learning rate (8 hidden neurons, 1000 epochs)")
for learning_rate in [0.001, 0.01, 0.1, 0.5]:
    accuracies, training_times = cross_validate(8, learning_rate, 1000)
    print("Learning rate", learning_rate,
          "  mean accuracy", round(np.mean(accuracies) * 100, 1), "%")

print()
print("c) Number of epochs (8 hidden neurons, learning rate 0.1)")
for n_epochs in [100, 500, 1000, 2000]:
    accuracies, training_times = cross_validate(8, 0.1, n_epochs)
    print("Epochs", n_epochs,
          "  mean accuracy", round(np.mean(accuracies) * 100, 1), "%",
          "  mean training time", round(np.mean(training_times) * 1000, 1), "ms")

# ---------------------------------------------------------------
# Experiment 2: cross-validation results of the final network
# ---------------------------------------------------------------
accuracies, training_times = cross_validate(N_HIDDEN, LEARNING_RATE, N_EPOCHS)

print()
print("Experiment 2: final network (", N_HIDDEN, "hidden neurons, learning rate", LEARNING_RATE, ",", N_EPOCHS, "epochs )")
print("Mean accuracy:      ", round(np.mean(accuracies) * 100, 1), "%")
print("Standard deviation: ", round(np.std(accuracies) * 100, 1), "%")
print("Mean training time: ", round(np.mean(training_times) * 1000, 1), "ms")

# ---------------------------------------------------------------
# Experiment 3: the same network without standardisation
# ---------------------------------------------------------------
accuracies, training_times = cross_validate(N_HIDDEN, LEARNING_RATE, N_EPOCHS, use_standardisation=False)

print()
print("Experiment 3: final network WITHOUT standardisation")
print("Mean accuracy:      ", round(np.mean(accuracies) * 100, 1), "%")

# ---------------------------------------------------------------
# Experiment 4: different random starting weights on the same split
# ---------------------------------------------------------------
X_train, y_train, X_test, y_test = stratified_split(X, y)

results = []
for seed in range(20):
    acc, training_time = train_and_test(X_train, y_train, X_test, y_test, N_HIDDEN, LEARNING_RATE, N_EPOCHS, seed)
    results.append(acc)

print()
print("Experiment 4: 20 different random starting weights (same train/test split)")
print("Lowest accuracy: ", round(min(results) * 100, 1), "%")
print("Highest accuracy:", round(max(results) * 100, 1), "%")
print("Mean accuracy:   ", round(np.mean(results) * 100, 1), "%")

# ---------------------------------------------------------------
# Experiment 5: noise test
# The network is trained on clean data, then tested on noisy copies of the test set
# ---------------------------------------------------------------
mean, std = standardise_fit(X_train)
network = create_network(4, N_HIDDEN, 3, 0)
train(network, standardise(X_train, mean, std), y_train, N_EPOCHS, LEARNING_RATE)
feature_std = X_train.std(axis=0)  # standard deviation of each measurement

print()
print("Experiment 5: noise test (average of 20 noisy copies of the test set)")

for level in [0.0, 0.1, 0.2, 0.3, 0.5, 1.0]:
    results = []
    for seed in range(20):
        X_noisy = add_noise(X_test, level, feature_std, seed)
        predictions = predict(network, standardise(X_noisy, mean, std))
        results.append(accuracy(y_test, predictions))
    print("Noise level", level, "  accuracy", round(np.mean(results) * 100, 1), "%")

# ---------------------------------------------------------------
# Experiment 6: data test (how much training data is needed)
# The network is trained on only part of the training set
# ---------------------------------------------------------------
print()
print("Experiment 6: less training data (average of 20 random subsets)")

for fraction in [0.1, 0.2, 0.3, 0.5, 1.0]:
    results = []
    for seed in range(20):
        keep = subsample(y_train, fraction, seed)
        acc, training_time = train_and_test(X_train[keep], y_train[keep], X_test, y_test,
                                            N_HIDDEN, LEARNING_RATE, N_EPOCHS, seed)
        results.append(acc)
    print("Training flowers", len(keep), "  accuracy", round(np.mean(results) * 100, 1), "%")
