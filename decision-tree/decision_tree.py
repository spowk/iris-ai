# decision_tree.py
# A decision tree classifier written from scratch (symbolic AI).
# It learns IF ... THEN rules from the training data using entropy and
# information gain, in the style of the ID3 / C4.5 algorithms.
# This file only contains functions; main.py and experiments.py use them.

import numpy as np

from load_data import CLASS_NAMES, FEATURE_NAMES


def entropy(labels):
    """Return the entropy (in bits) of a list of class labels.

    0 means all flowers are the same species (a pure group);
    1.585 is the most mixed a group of three species can be.
    """
    counts = np.bincount(labels, minlength=3)
    total = len(labels)

    result = 0.0
    for count in counts:
        if count == 0:
            continue  # log2(0) is undefined, so skip empty species
        p = count / total
        result = result - p * np.log2(p)
    return result


def information_gain(labels, left_labels, right_labels):
    """How much the entropy drops when we split labels into left and right."""
    n = len(labels)
    left_part = (len(left_labels) / n) * entropy(left_labels)
    right_part = (len(right_labels) / n) * entropy(right_labels)
    return entropy(labels) - (left_part + right_part)


def find_best_split(X, y, min_branch):
    """Try every measurement and every threshold; return the best yes/no question.

    Returns the feature, the threshold and the information gain.
    If no question improves the group, the feature is None.
    """
    best_feature = None
    best_threshold = None
    best_gain = 0.0

    for feature in range(4):
        # All different values of this measurement, sorted
        values = np.unique(X[:, feature])

        # Try a threshold halfway between each pair of neighbouring values
        for i in range(len(values) - 1):
            threshold = (values[i] + values[i + 1]) / 2

            left = y[X[:, feature] <= threshold]
            right = y[X[:, feature] > threshold]

            # C4.5 rule: skip this question if one side would be too small
            if len(left) < min_branch or len(right) < min_branch:
                continue

            gain = information_gain(y, left, right)
            if gain > best_gain:
                best_feature = feature
                best_threshold = threshold
                best_gain = gain

    return best_feature, best_threshold, best_gain


def make_leaf(y):
    """A leaf is a final answer: the most common species in the group."""
    counts = np.bincount(y, minlength=3)
    most_common = int(np.argmax(counts))
    return {"leaf": True, "species": most_common, "counts": counts}


def build_tree(X, y, min_size=10, min_branch=2):
    """Build the tree recursively. Each node is a dictionary.

    min_size   : a group with fewer flowers than this is not split (pre-pruning)
    min_branch : each side of a split must keep at least this many flowers
    """

    # Stop if the group is pure (only one species): make a leaf
    if len(np.unique(y)) == 1:
        return make_leaf(y)

    # Stop if the group is too small to split (pre-pruning): make a leaf
    if len(y) < min_size:
        return make_leaf(y)

    feature, threshold, gain = find_best_split(X, y, min_branch)

    # Stop if no question improves the group: make a leaf
    if feature is None:
        return make_leaf(y)

    # Otherwise split the flowers and build a smaller tree for each side
    yes = X[:, feature] <= threshold
    no = X[:, feature] > threshold

    yes_branch = build_tree(X[yes], y[yes], min_size, min_branch)
    no_branch = build_tree(X[no], y[no], min_size, min_branch)

    # Post-pruning: if both sides are leaves with the same answer,
    # the question is useless, so replace it with a single leaf
    if yes_branch["leaf"] == True and no_branch["leaf"] == True:
        if yes_branch["species"] == no_branch["species"]:
            return make_leaf(y)

    node = {}
    node["leaf"] = False
    node["feature"] = feature
    node["threshold"] = threshold
    node["yes"] = yes_branch
    node["no"] = no_branch
    return node


def predict_one(node, flower):
    """Follow the questions down the tree until we reach a leaf."""
    while node["leaf"] == False:
        feature = node["feature"]
        if flower[feature] <= node["threshold"]:
            node = node["yes"]
        else:
            node = node["no"]
    return node["species"]


def predict(tree, X):
    """Predict the species of every flower in X."""
    predictions = []
    for flower in X:
        predictions.append(predict_one(tree, flower))
    return np.array(predictions)


def explain(node, flower):
    """Classify one flower and print every rule it passed through (the explanation)."""
    print("Flower:", flower)

    while node["leaf"] == False:
        name = FEATURE_NAMES[node["feature"]]
        value = flower[node["feature"]]
        threshold = round(node["threshold"], 2)

        if value <= node["threshold"]:
            print("   ", name, "=", value, "which is <=", threshold, "-> TRUE")
            node = node["yes"]
        else:
            print("   ", name, "=", value, "which is >", threshold, "-> TRUE")
            node = node["no"]

    print("    THEREFORE the species is", CLASS_NAMES[node["species"]])
    return node["species"]


def count_leaves(node):
    """Count the leaves of the tree. Each leaf is one rule."""
    if node["leaf"] == True:
        return 1
    return count_leaves(node["yes"]) + count_leaves(node["no"])


def print_tree(node, indent=""):
    """Print the tree as IF ... THEN rules."""
    if node["leaf"] == True:
        print(indent + "THEN", CLASS_NAMES[node["species"]], node["counts"])
        return

    name = FEATURE_NAMES[node["feature"]]
    threshold = round(node["threshold"], 2)

    print(indent + "IF", name, "<=", threshold)
    print_tree(node["yes"], indent + "    ")

    print(indent + "IF", name, ">", threshold)
    print_tree(node["no"], indent + "    ")
