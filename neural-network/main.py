# main.py
# Connectionist AI project: trains the Multi-Layer Perceptron on 70% of the
# Iris data, tests it on the other 30% and shows what the network learned.
#
# Run with:   python main.py

import time

import numpy as np

from load_data import load_iris, stratified_split, CLASS_NAMES
from mlp import standardise_fit, standardise, create_network, count_weights
from mlp import train, predict, predict_probabilities
from metrics import print_report

# Settings of the network (compared with other settings in experiments.py)
N_HIDDEN = 8          # neurons in the hidden layer
LEARNING_RATE = 0.1   # size of each gradient descent step
N_EPOCHS = 1000       # passes through the training data
SEED = 0              # seed for the random starting weights

# 1. Load the data and split it into training (70%) and test (30%) sets
X, y = load_iris()
X_train, y_train, X_test, y_test = stratified_split(X, y)

print("Training flowers:", len(X_train))
print("Test flowers:    ", len(X_test))

# 2. Data pre-processing: standardise the measurements.
#    The mean and standard deviation come from the TRAINING data only,
#    so no information from the test set leaks into training.
mean, std = standardise_fit(X_train)
X_train_std = standardise(X_train, mean, std)
X_test_std = standardise(X_test, mean, std)

# 3. Create the network and train it, and time how long it takes
network = create_network(4, N_HIDDEN, 3, SEED)

print()
print("Network: 4 inputs ->", N_HIDDEN, "hidden neurons (ReLU) -> 3 outputs (softmax)")
print("Number of weights and biases:", count_weights(network))

start = time.perf_counter()
losses = train(network, X_train_std, y_train, N_EPOCHS, LEARNING_RATE)
training_time = time.perf_counter() - start

print()
print("Loss during training (lower is better):")
for epoch in range(0, N_EPOCHS, 100):
    print("  epoch", epoch, " loss", round(losses[epoch], 4))
print("  epoch", N_EPOCHS - 1, " loss", round(losses[-1], 4))
print("Training time:", round(training_time * 1000, 1), "ms")

# 4. Test the network on the test data
start = time.perf_counter()
predictions = predict(network, X_test_std)
testing_time = time.perf_counter() - start

print()
print("Results on the test set:")
print_report(y_test, predictions)
print("Testing time:", round(testing_time * 1000, 2), "ms for", len(X_test), "flowers")

# 5. What the network gives us for one test flower of each species:
#    a probability for each species, but no reason for its decision
print()
print("Predictions (probability of each species):")
probabilities = predict_probabilities(network, X_test_std)
for i in [0, 15, 30]:
    print()
    print("Flower:", X_test[i])
    for species in range(3):
        print("   ", CLASS_NAMES[species], round(probabilities[i][species] * 100, 1), "%")
    print("    (correct answer:", CLASS_NAMES[y_test[i]] + ")")

# 6. The "knowledge" of the network is just numbers (the black box)
print()
print("Weights from the 4 inputs to the first hidden neuron:")
print(np.round(network["W1"][:, 0], 3))
