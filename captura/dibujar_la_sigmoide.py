import numpy as np
import matplotlib.pyplot as plt

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

x = np.linspace(-10, 10, 400)
y = sigmoid(x)

plt.plot(x, y)
plt.axvline(0)
plt.axhline(0.5)
plt.title("Función sigmoide")
plt.xlabel("x")
plt.ylabel("σ(x)")
plt.show()