# Logic Gate Implementation with Perceptron

import numpy as np

class LogicGate:
    def output(self, x1, x2, w, b):
        x = np.array([x1, x2])
        w = np.array(w)
        out = (np.dot(w, x)+b > 0).astype(int)
        return out
  
    def and_gate(self, x1, x2):
        return self.output(x1, x2, w=[1, 1], b=-1)
    
    def or_gate(self, x1, x2):
        return self.output(x1, x2, w=[1, 1], b=0)
    
    def nand_gate(self, x1, x2):
        return self.output(x1, x2, w =[-1, -1], b=2)
    
    def nor_gate(self, x1, x2):
        return self.output(x1, x2, w=[-2, -3], b=1)
    
    def xor_gate(self, x1, x2):
        p1 = self.nand_gate(x1, x2)
        p2 = self.or_gate(x1, x2)
        return self.and_gate(p1, p2)