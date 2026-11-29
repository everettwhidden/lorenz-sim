import numpy as np
from vispy import app, scene
from lorenz import lorenz, rk4_step


SPEED_LO = 20.0
SPEED_HI = 250.0
SLOW = np.array([0.35, 0.1, 0.6])    # dark purple
FAST = np.array([1.0, 0.55, 0.15])   # orange

def speed_colors(state: np.ndarray) -> np.ndarray:
    """state: (N, 3) positions. returns (N, 3) RGB colors based on speed."""
    speed = np.linalg.norm(lorenz(state), axis=1)
    t = np.clip((speed - SPEED_LO) / (SPEED_HI - SPEED_LO), 0.0, 1.0)
    return SLOW + t[:, np.newaxis] * (FAST - SLOW)


canvas = scene.SceneCanvas(keys="interactive", bgcolor="black", size=(1200, 800), show=True)
view = canvas.central_widget.add_view()
view.camera = scene.TurntableCamera(fov=45, distance=120, center=(0, 0, 25))


# particles
N = 5000
K = 50
state = np.random.normal((1, 1, 1), 0.01, (N, 3))
history = np.repeat(state[np.newaxis], K, axis=0)
color_history = np.repeat(speed_colors(state)[np.newaxis], K, axis=0)
fade = np.linspace(1.0, 0.0, K)
colors = np.zeros((K * N, 4))
colors[:, 3] = np.repeat(fade, N) * 0.2
colors = colors.astype(np.float32)

markers = scene.visuals.Markers(parent=view.scene)
markers.set_gl_state("additive", depth_test=False)



def draw():
    colors[:, :3] = color_history.reshape(-1, 3)
    markers.set_data(history.reshape(-1, 3).astype(np.float32), size=2, edge_width=0,
                     face_color=colors)
    

def update(event):
    global state
    for i in range(3): 
        state = rk4_step(lorenz, state, 0.01)
        history[1:] = history[:-1]
        history[0] = state
        color_history[1:] = color_history[:-1]
        color_history[0] = speed_colors(state)

    draw()

draw()
timer = app.Timer(interval=1 / 60, connect=update, start=True)
@canvas.events.close.connect
def on_close(event):
    timer.stop()
app.run()