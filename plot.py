import numpy as np
import matplotlib.pyplot as plt
from lorenz import simulate



if __name__ == "__main__":
    state = np.array([[1.0, 1.0, 1.0]])
    dt = 0.01

    path = simulate(state, dt, 10000)

    fig = plt.figure()
    ax = fig.add_subplot(projection="3d")
    ax.plot(path[:,0, 0], path[:,0, 1], path[:,0,2], linewidth=0.5)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    plt.show()