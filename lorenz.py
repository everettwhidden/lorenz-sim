import numpy as np

sigma = 10
rho = 28
beta = 8/3

def lorenz(state: np.ndarray) -> np.ndarray:
    x = state[:,0]
    y = state[:,1]
    z = state[:,2]
    dx = sigma * (y - x)
    dy = x*(rho - z) - y
    dz = x*y - beta*z

    arr = np.stack([dx, dy, dz], axis=1)
    return arr

def rk4_step(f, s: np.ndarray, dt: float) -> np.ndarray:
    k1 = f(s)
    k2 = f(s + (dt/2)*k1)
    k3 = f(s + (dt/2)*k2)
    k4 = f(s + dt*k3)
    snew = s + (dt/6)*(k1 + 2*k2 + 2*k3 + k4)
    return snew


if __name__ == "__main__":
    state = np.array([[1.0, 1.0, 1.0]])
    print(lorenz(state))
    print(rk4_step(lorenz, state, 0.01))