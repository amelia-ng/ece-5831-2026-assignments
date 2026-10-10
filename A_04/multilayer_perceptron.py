# Logic Gate Implementation with Perceptron

import numpy as np

## input : 3 neurons
## layer 1: 5 neurons (sigmoid)
## layer 2: 5 neurons (sigmoid)
## layer 3: 2 neurons (sigmoid)
## output: 2 neurons (relu)
## weights & bias: any values


class MultilayerPerceptron():
    def __init__(self):
        self.layer = [3, 5, 5, 2, 2]

        rng = np.random.default_rng(seed=1)
        self.weights = []
        self.bias = []

        for i in range(len(self.layer) -1):
            n_in = self.layer[i]
            n_out = self.layer[i+1]
            self.weights.append(rng.normal(0, 2, size = (n_in, n_out)))
            self.bias.append(rng.normal(0, 2, size= n_out))

    def sigmoid(self, z):
        return 1/(1+np.exp(-z))

    def relu(self, z):
        return np.maximum(0, z)
    
    def forward(self, x):
        a0 = np.asarray(x, dtype="float")

        # Layer 1. input: 3 neuron --> output: 5 neurons, sigmoid
        z1 = a0 @ self.weights[0] + self.bias[0]
        a1 = self.sigmoid(z1)

        # Layer 2. input: 5 neurons -> output: 5 neurons, sigmoid
        z2 = a1 @ self.weights[1] + self.bias[1]
        a2 = self.sigmoid(z2)

        # Layer 3. input: 5 neurons -> output: 2 neurons, sigmoid
        z3 = a2 @ self.weights[2] + self.bias[2]
        a3 = self.sigmoid(z3)

        # Layer 4. input: 2 neurons -> output: 2 neurons, sigmoid
        z4 = a3 @ np.abs(self.weights[3]) + np.abs(self.bias[3])
        a4 = self.relu(z4)

        return a4


        

  