# experiments.py
# Experiments for the symbolic AI project (decision tree).
# The connectionist project runs the same experiments with the same
# folds, noise and seeds, so the two systems can be compared fairly.
#
#   1. Cross-validation to choose MIN_SIZE (without looking at the test set)
#   2. Cross-validation results of the final tree (accuracy and training time)
#   3. Noise test: how the accuracy drops when the measurements are noisy
#   4. Data test: how the accuracy changes with less training data
#
# Run with:   python experiments.py

import time

import numpy as np

from load_data import load_iris, stratified_split, stratified_folds, fold_split, add_noise, subsample
from decision_tree import build_tree, predict, count_leaves
from metrics import accuracy

MIN_BRANCH = 2
REPEATS = 5   # cross-validation is repeated 5 times with different folds
K = 10        # 10-fold cross-validation

X, y = load_iris()


def cross_validate(min_size):
    """Run REPEATS x 10-fold cross-validation and return the lists of results."""
    accuracies = []
    rule_counts = []
    training_times = []

    for repeat in range(REPEATS):
        folds = stratified_folds(y, K, seed=repeat)

        for i in range(K):
            train_positions, test_positions = fold_split(folds, i)

            start = time.perf_counter()
            tree = build_tree(X[train_positions], y[train_positions], min_size, MIN_BRANCH)
            training_times.append(time.perf_counter() - start)

            predictions = predict(tree, X[test_positions])
            accuracies.append(accuracy(y[test_positions], predictions))
            rule_counts.append(count_leaves(tree))

    return accuracies, rule_counts, training_times


# ---------------------------------------------------------------
# Experiment 1: choose MIN_SIZE with cross-validation
# ---------------------------------------------------------------
print("Experiment 1: choosing MIN_SIZE with", REPEATS, "x", K, "-fold cross-validation")

for min_size in [2, 5, 10, 15, 20]:
    accuracies, rule_counts, training_times = cross_validate(min_size)
    print("MIN_SIZE", min_size,
          "  mean accuracy", round(np.mean(accuracies) * 100, 1), "%",
          "  mean number of rules", round(np.mean(rule_counts), 1))

# ---------------------------------------------------------------
# Experiment 2: cross-validation results of the final tree
# ---------------------------------------------------------------
FINAL_MIN_SIZE = 10
accuracies, rule_counts, training_times = cross_validate(FINAL_MIN_SIZE)

print()
print("Experiment 2: final tree (MIN_SIZE =", FINAL_MIN_SIZE, ")")
print("Mean accuracy:      ", round(np.mean(accuracies) * 100, 1), "%")
print("Standard deviation: ", round(np.std(accuracies) * 100, 1), "%")
print("Mean training time: ", round(np.mean(training_times) * 1000, 2), "ms")
print("Mean number of rules:", round(np.mean(rule_counts), 1))

# ---------------------------------------------------------------
# Experiment 3: noise test (brittleness)
# The tree is trained on clean data, then tested on noisy copies of the test set
# ---------------------------------------------------------------
X_train, y_train, X_test, y_test = stratified_split(X, y)
tree = build_tree(X_train, y_train, FINAL_MIN_SIZE, MIN_BRANCH)
feature_std = X_train.std(axis=0)  # standard deviation of each measurement

print()
print("Experiment 3: noise test (average of 20 noisy copies of the test set)")

for level in [0.0, 0.1, 0.2, 0.3, 0.5, 1.0]:
    results = []
    for seed in range(20):
        X_noisy = add_noise(X_test, level, feature_std, seed)
        results.append(accuracy(y_test, predict(tree, X_noisy)))
    print("Noise level", level, "  accuracy", round(np.mean(results) * 100, 1), "%")

# ---------------------------------------------------------------
# Experiment 4: data test (how much training data is needed)
# The tree is trained on only part of the training set
# ---------------------------------------------------------------
print()
print("Experiment 4: less training data (average of 20 random subsets)")

for fraction in [0.1, 0.2, 0.3, 0.5, 1.0]:
    results = []
    rules = []
    for seed in range(20):
        keep = subsample(y_train, fraction, seed)
        small_tree = build_tree(X_train[keep], y_train[keep], FINAL_MIN_SIZE, MIN_BRANCH)
        results.append(accuracy(y_test, predict(small_tree, X_test)))
        rules.append(count_leaves(small_tree))
    print("Training flowers", len(keep),
          "  accuracy", round(np.mean(results) * 100, 1), "%",
          "  number of rules", round(np.mean(rules), 1))
