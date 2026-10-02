# Test LogicGate class
import numpy as np
from logic_gate import LogicGate

inputs = [(0, 0), (0, 1), (1, 0), (1,1)]
expected_output = {
    "and_gate": [0, 0, 0, 1], #Out = 1 only if A = B =1
    "or_gate": [0, 1, 1, 1], # Out = 1 if A = 1 or B = 1 or both = 1
    "nand_gate": [1, 1, 1, 0], # Out = 0 only if A = B = 1
    "nor_gate": [1, 0, 0, 0], # Out = 1 only if A = B = 0
    "xor_gate": [0, 1, 1, 0] # Out = 1 only if exactly 1 input A or B = 1
}


def main():
    lg = LogicGate()
    for name, expected in expected_output.items():
        # Get the corresponding method from LogicGate
        function = getattr(lg, name)
        # Store outputs for all four inputs
        results = []
        for x1, x2 in inputs:
            out = function(x1, x2)
            results.append(out)
        results = np.array(results)
        expected = np.array(expected)
        check_results = np.array_equal(results, expected)

        print(f"Logic Gate: {name}:")
        print(f"Expected: {expected}")
        print(f"Results: {results}")
        print(f"{"Correct" if check_results else "FAIL"}")
        
if __name__ == "__main__":
    main()