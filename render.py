import numpy as np
from vispy import app, scene
from lorenz import lorenz, rk4_step

canvas = scene.SceneCanvas(keys="interactive", bgcolor="black", size=(1200, 800), show=True)
view = canvas.central_widget.add_view()
view.camera = scene.TurntableCamera(fov=45, distance=120, center=(0, 0, 25))

# particles
N = 5000
state = np.random.normal((1, 1, 1), 0.01, (N, 3))

markers = scene.visuals.Markers(parent=view.scene)
markers.set_gl_state("additive", depth_test=False)

def draw():
    markers.set_data(state.astype(np.float32), size=3, edge_width=0,
                     face_color=(0.3, 0.6, 1.0, 0.6))

def update(event):
    global state
    for i in range(3): 
        state = rk4_step(lorenz, state, 0.01)
    draw()

draw()
timer = app.Timer(interval=1 / 60, connect=update, start=True)
app.run()