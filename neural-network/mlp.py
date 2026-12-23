# mlp.py
# A Multi-Layer Perceptron (MLP) written from scratch with NumPy (connectionist AI).
#
# Architecture:  4 inputs -> one hidden layer (ReLU) -> 3 outputs (softmax)
# Training:      back-propagation with plain gradient descent
#
# This file only contains functions; main.py and experiments.py use them.

import numpy as np


# ---------------------------------------------------------------
# Data pre-processing
# ---------------------------------------------------------------

def standardise_fit(X_train):
    """Work out the mean and standard deviation of each measurement (training data only)."""
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    return mean, std


def standardise(X, mean, std):
    """Rescale each measurement so it has mean 0 and standard deviation 1."""
    return (X - mean) / std


def one_hot(y):
    """Turn species numbers into target vectors, e.g. 1 -> [0, 1, 0]."""
    Y = np.zeros((len(y), 3))
    for i in range(len(y)):
        Y[i][y[i]] = 1
    return Y


# ---------------------------------------------------------------
# Activation functions
# ---------------------------------------------------------------

def relu(z):
    """ReLU: negative numbers become 0, positive numbers stay the same."""
    return np.maximum(0, z)


def relu_derivative(z):
    """Slope of ReLU: 1 where z is positive, 0 elsewhere."""
    return np.where(z > 0, 1.0, 0.0)


def softmax(z):
    """Turn the output scores of each flower into probabilities that add up to 1.

    z has one row per flower and one column per species.
    axis=1 means "work along each row", i.e. one flower at a time.
    keepdims=True keeps the result as a column, so it can be used with z.
    """
    largest = z.max(axis=1, keepdims=True)
    z = z - largest  # subtracting the largest score stops exp() from overflowing
    exp_z = np.exp(z)
    row_totals = exp_z.sum(axis=1, keepdims=True)
    return exp_z / row_totals


# ---------------------------------------------------------------
# The network
# ---------------------------------------------------------------

def create_network(n_inputs, n_hidden, n_outputs, seed):
    """Create a network with small random weights. Each layer has weights W and biases b."""
    rng = np.random.default_rng(seed)
    network = {}

    # He initialisation: random weights scaled to the number of inputs of the layer
    network["W1"] = rng.normal(0, np.sqrt(2 / n_inputs), (n_inputs, n_hidden))
    network["b1"] = np.zeros(n_hidden)
    network["W2"] = rng.normal(0, np.sqrt(2 / n_hidden), (n_hidden, n_outputs))
    network["b2"] = np.zeros(n_outputs)
    return network


def count_weights(network):
    """Total number of weights and biases the network learns."""
    total = 0
    for name in ["W1", "b1", "W2", "b2"]:
        total = total + network[name].size
    return total


def forward(network, X):
    """Forward pass: send the flowers through the network.

    The @ symbol is matrix multiplication. X @ W1 works out the weighted
    sum of the inputs for every hidden neuron and every flower at once,
    instead of writing loops over flowers, neurons and inputs.

    Returns the values we need later for back-propagation.
    """
    # Hidden layer: weighted sum of the inputs, then ReLU
    z1 = X @ network["W1"] + network["b1"]
    a1 = relu(z1)

    # Output layer: weighted sum of the hidden values, then softmax
    z2 = a1 @ network["W2"] + network["b2"]
    probabilities = softmax(z2)

    return z1, a1, probabilities


def cross_entropy(probabilities, Y):
    """Loss: how wrong the network is. 0 means perfect."""
    tiny = 1e-12  # a very small number (0.000000000001) so we never take log(0)
    return -np.mean(np.sum(Y * np.log(probabilities + tiny), axis=1))


def train(network, X, y, n_epochs=1000, learning_rate=0.1):
    """Train the network with back-propagation and gradient descent.

    One epoch = one pass through all the training flowers.
    Returns the loss after every epoch, so we can see the network learning.
    """
    Y = one_hot(y)
    n = len(X)
    losses = []

    for epoch in range(n_epochs):
        # 1. Forward pass: make predictions with the current weights
        z1, a1, probabilities = forward(network, X)
        losses.append(cross_entropy(probabilities, Y))

        # 2. Back-propagation: work out how much each weight caused the error
        #    Error at the output layer (for softmax + cross-entropy this is simply P - Y)
        #    .T is the transpose of a matrix (rows become columns), needed so
        #    the matrix multiplications below have matching sizes
        error_output = (probabilities - Y) / n
        grad_W2 = a1.T @ error_output
        grad_b2 = error_output.sum(axis=0)

        #    Send the error back to the hidden layer
        error_hidden = (error_output @ network["W2"].T) * relu_derivative(z1)
        grad_W1 = X.T @ error_hidden
        grad_b1 = error_hidden.sum(axis=0)

        # 3. Gradient descent: move every weight a small step against its gradient
        network["W1"] = network["W1"] - learning_rate * grad_W1
        network["b1"] = network["b1"] - learning_rate * grad_b1
        network["W2"] = network["W2"] - learning_rate * grad_W2
        network["b2"] = network["b2"] - learning_rate * grad_b2

    return losses


def predict_probabilities(network, X):
    """Return the probability of each species for every flower."""
    z1, a1, probabilities = forward(network, X)
    return probabilities


def predict(network, X):
    """Return the species with the highest probability for every flower."""
    probabilities = predict_probabilities(network, X)
    return np.argmax(probabilities, axis=1)
