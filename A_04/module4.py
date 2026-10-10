import numpy as np
from multilayer_perceptron import MultilayerPerceptron

def main():
    mlp = MultilayerPerceptron()
    test_x = [[1.0, 0.5, -1.5], [0.01, 0.0, -0.05], [5.0, -3.5, 0.2]]
    for x in test_x:
        print(f"Input: {x}")
        y = mlp.forward(x)
        print("Output of MLP:", y)

if __name__ == "__main__":
    main()
