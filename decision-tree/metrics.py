# metrics.py
# Functions to measure how well a classifier performs.
# An identical copy of this file is used in BOTH projects.

import numpy as np

from load_data import CLASS_NAMES


def confusion_matrix(y_true, y_pred):
    """Count how often each true species (row) was predicted as each species (column)."""
    matrix = np.zeros((3, 3), dtype=int)

    for i in range(len(y_true)):
        true_species = y_true[i]
        predicted_species = y_pred[i]
        matrix[true_species][predicted_species] = matrix[true_species][predicted_species] + 1

    return matrix


def accuracy(y_true, y_pred):
    """Fraction of flowers that were classified correctly."""
    correct = 0
    for i in range(len(y_true)):
        if y_true[i] == y_pred[i]:
            correct = correct + 1
    return correct / len(y_true)


def precision_recall_f1(matrix):
    """Return three lists with the precision, recall and F1 score of each species.

    precision = of all flowers PREDICTED as this species, how many really were it
    recall    = of all flowers that REALLY are this species, how many were found
    F1        = a single score that combines precision and recall
    """
    precision = []
    recall = []
    f1 = []

    for species in range(3):
        true_positives = matrix[species][species]
        predicted_total = matrix[:, species].sum()  # column total
        actual_total = matrix[species, :].sum()     # row total

        if predicted_total > 0:
            p = true_positives / predicted_total
        else:
            p = 0.0

        if actual_total > 0:
            r = true_positives / actual_total
        else:
            r = 0.0

        if p + r > 0:
            f = 2 * p * r / (p + r)
        else:
            f = 0.0

        precision.append(p)
        recall.append(r)
        f1.append(f)

    return precision, recall, f1


def print_report(y_true, y_pred):
    """Print the confusion matrix and the precision, recall, F1 and accuracy."""
    matrix = confusion_matrix(y_true, y_pred)
    precision, recall, f1 = precision_recall_f1(matrix)

    print("Confusion matrix (rows = true species, columns = predicted species):")
    print("Order of the columns: setosa, versicolor, virginica")
    for species in range(3):
        print(CLASS_NAMES[species], matrix[species])

    print()
    for species in range(3):
        print(CLASS_NAMES[species])
        print("    precision:", round(precision[species], 3))
        print("    recall:   ", round(recall[species], 3))
        print("    F1:       ", round(f1[species], 3))

    print()
    print("Accuracy:", round(accuracy(y_true, y_pred) * 100, 1), "%")
