# main.py
# Symbolic AI project: trains the decision tree on 70% of the Iris data,
# prints the rules it learned, tests it on the other 30% and explains
# some of its decisions.
#
# Run with:   python main.py

import time

from load_data import load_iris, stratified_split, CLASS_NAMES
from decision_tree import build_tree, predict, explain, print_tree, count_leaves
from metrics import print_report

# Settings of the tree (chosen with cross-validation in experiments.py)
MIN_SIZE = 10    # a group with fewer flowers than this is not split
MIN_BRANCH = 2   # each side of a split must keep at least this many flowers

# 1. Load the data and split it into training (70%) and test (30%) sets
X, y = load_iris()
X_train, y_train, X_test, y_test = stratified_split(X, y)

print("Training flowers:", len(X_train))
print("Test flowers:    ", len(X_test))

# 2. Learn the tree from the training data, and time how long it takes
start = time.perf_counter()
tree = build_tree(X_train, y_train, MIN_SIZE, MIN_BRANCH)
training_time = time.perf_counter() - start

print()
print("The rules the tree learned:")
print_tree(tree)
print()
print("Number of rules:", count_leaves(tree))
print("Training time:", round(training_time * 1000, 2), "ms")

# 3. Test the tree on the test data
start = time.perf_counter()
predictions = predict(tree, X_test)
testing_time = time.perf_counter() - start

print()
print("Results on the test set:")
print_report(y_test, predictions)
print("Testing time:", round(testing_time * 1000, 2), "ms for", len(X_test), "flowers")

# 4. Explain the decision for one test flower of each species
#    (the test set holds 15 Setosa, then 15 Versicolor, then 15 Virginica)
print()
print("Explanations:")
for i in [0, 15, 30]:
    print()
    explain(tree, X_test[i])
    print("    (correct answer:", CLASS_NAMES[y_test[i]] + ")")
