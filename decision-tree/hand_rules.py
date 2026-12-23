# hand_rules.py
# A small rule-based expert system with three rules written BY HAND,
# after looking at the training data (smallest, largest and average value
# of each measurement per species). It is used as a comparison for the
# decision tree, which finds its rules automatically.
#
# Run with:   python hand_rules.py

from load_data import load_iris, stratified_split, CLASS_NAMES
from metrics import print_report


def classify(flower):
    """Return the species number (0, 1 or 2) for one flower using hand-written rules."""
    petal_length = flower[2]
    petal_width = flower[3]

    # Rule 1: Setosa has very short petals
    if petal_length < 2.5:
        return 0  # Iris-setosa

    # Rule 2: of the other two, Versicolor has narrower petals
    if petal_width <= 1.7:
        return 1  # Iris-versicolor

    # Rule 3: everything else
    return 2  # Iris-virginica


# Use the same training/test split as the other programs
X, y = load_iris()
X_train, y_train, X_test, y_test = stratified_split(X, y)

# Classify every test flower and show the mistakes
predictions = []
for i in range(len(X_test)):
    prediction = classify(X_test[i])
    predictions.append(prediction)

    if prediction != y_test[i]:
        print("Mistake: flower", X_test[i], "predicted", CLASS_NAMES[prediction],
              "but it is", CLASS_NAMES[y_test[i]])

print()
print("Results of the hand-written rules on the test set:")
print_report(y_test, predictions)
