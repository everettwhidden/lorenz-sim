import numpy as np

sigma = 10
rho = 28
beta = 8/3

def lorenz(state = np.ndarray) -> np.ndarray:
    x = state[:,0]
    y = state[:,1]
    z = state[:,2]
    dx = sigma * (y - x)
    dy = x*(rho - z) - y
    dz = x*y - beta*z

    arr = np.stack([dx, dy, dz], axis=1)
    return arr

if __name__ == "__main__":
    state = np.array([[1.0, 1.0, 1.0]])
    print(lorenz(state))