# load_data.py
# Functions to load the Iris dataset and split it into training and test sets.
# An identical copy of this file is used in BOTH projects, so the symbolic and
# the connectionist systems are trained and tested on exactly the same flowers.

import numpy as np

# The three species, in the order we number them (0, 1, 2)
CLASS_NAMES = ["Iris-setosa", "Iris-versicolor", "Iris-virginica"]

# The four measurements of each flower, in the order they appear in the file
FEATURE_NAMES = ["sepal length", "sepal width", "petal length", "petal width"]


def load_iris(filename="iris.data"):
    """Read the UCI file and return X (the measurements) and y (the species as numbers)."""
    features = []
    labels = []

    with open(filename) as file:
        for line in file:
            line = line.strip()

            # Skip the empty line at the end of the file
            if line == "":
                continue

            values = line.split(",")

            # The first four values are the measurements
            measurements = [float(values[0]), float(values[1]), float(values[2]), float(values[3])]
            features.append(measurements)

            # The fifth value is the species name, which we turn into a number
            labels.append(CLASS_NAMES.index(values[4]))

    X = np.array(features)
    y = np.array(labels)
    return X, y


def stratified_split(X, y, seed=42):
    """Split the data into 70% training and 30% test.

    The split is done separately for each species, so both sets keep
    the same balance of species (stratified split).
    """
    rng = np.random.default_rng(seed)
    train_positions = []
    test_positions = []

    for species in range(3):
        # Positions of all flowers of this species, in a random order
        positions = np.where(y == species)[0]
        positions = rng.permutation(positions)

        # The first 70% go to training, the rest to testing
        n_train = int(len(positions) * 0.7)
        for p in positions[:n_train]:
            train_positions.append(p)
        for p in positions[n_train:]:
            test_positions.append(p)

    return X[train_positions], y[train_positions], X[test_positions], y[test_positions]


def stratified_folds(y, k=10, seed=0):
    """Divide the flowers into k folds for cross-validation.

    Each species is shuffled and then dealt out to the folds one by one,
    like dealing cards, so every fold has a similar mix of species.
    Returns a list of k lists of positions.
    """
    rng = np.random.default_rng(seed)

    folds = []
    for i in range(k):
        folds.append([])

    for species in range(3):
        positions = np.where(y == species)[0]
        positions = rng.permutation(positions)
        for i in range(len(positions)):
            # i % k is the remainder of i divided by k, so the folds are used
            # in turn: 0, 1, 2, ..., 9, 0, 1, 2, ...
            fold_number = i % k
            folds[fold_number].append(positions[i])

    return folds


def fold_split(folds, i):
    """Use fold i as the test set and all the other folds as the training set."""
    test_positions = folds[i]
    train_positions = []

    for j in range(len(folds)):
        if j != i:
            for p in folds[j]:
                train_positions.append(p)

    return train_positions, test_positions


def add_noise(X, level, feature_std, seed):
    """Return a copy of X with random Gaussian noise added to every measurement.

    level is the size of the noise as a fraction of each measurement's
    standard deviation (feature_std), e.g. 0.5 means half a standard deviation.
    """
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, 1.0, size=X.shape) * (level * feature_std)
    return X + noise


def subsample(y, fraction, seed):
    """Return the positions of a smaller training set that keeps the species balance."""
    rng = np.random.default_rng(seed)
    keep = []

    for species in range(3):
        positions = np.where(y == species)[0]
        positions = rng.permutation(positions)
        n_keep = int(round(len(positions) * fraction))
        if n_keep < 1:
            n_keep = 1  # keep at least one flower of each species
        for p in positions[:n_keep]:
            keep.append(p)

    return keep
