from lorenz import simulate
import numpy as np
import matplotlib.pyplot as plt

particles = np.array([[1, 1, 1], 
                     [1 + 1e-8, 1, 1]])
dt = 0.01 

path = simulate(particles, dt, 10000)

gap = path[:, 0, :] - path[:, 1, :]
distance = np.linalg.norm(gap, axis=1)
t = np.arange(10000) * dt


fig, ax = plt.subplots()
ax.plot(t, distance, linewidth=0.8)
ax.set_yscale("log")
ax.set_xlabel("time")
ax.set_ylabel("distance between particles")
ax.set_title("Two particles starting 1e-8 apart")
ax.grid(True, which="both", alpha=0.3)
plt.show()

fig = plt.figure()
ax = fig.add_subplot(projection="3d")
ax.plot(path[:, 0, 0], path[:, 0, 1], path[:, 0, 2], linewidth=0.5, label="particle 0")
ax.plot(path[:, 1, 0], path[:, 1, 1], path[:, 1, 2], linewidth=0.5, label="particle 1")
ax.legend()
plt.show()