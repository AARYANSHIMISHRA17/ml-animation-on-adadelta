
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# ------------------------------------------------
# STEP 1: Define the loss function
# ------------------------------------------------

def loss(x):
    return (x - 5) ** 2

def gradient(x):
    return 2 * (x - 5)


# ------------------------------------------------
# STEP 2: AdaDelta parameters
# ------------------------------------------------

x = -5.0
rho = 0.95
epsilon = 1e-6

Eg2 = 0
Edx2 = 0

iterations = 60

x_history = []
loss_history = []

# ------------------------------------------------
# STEP 3: AdaDelta optimization
# ------------------------------------------------

for i in range(iterations):

    g = gradient(x)

    # Accumulate squared gradients
    Eg2 = rho * Eg2 + (1 - rho) * g**2

    # Calculate update using AdaDelta
    delta_x = -np.sqrt(Edx2 + epsilon) / np.sqrt(Eg2 + epsilon) * g

    # Accumulate squared parameter updates
    Edx2 = rho * Edx2 + (1 - rho) * delta_x**2

    # Update parameter
    x = x + delta_x

    x_history.append(x)
    loss_history.append(loss(x))


# ------------------------------------------------
# STEP 4: Prepare graphs
# ------------------------------------------------

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

x_values = np.linspace(-6, 12, 300)
y_values = loss(x_values)

ax1.plot(x_values, y_values, label="Loss Function")
ax1.set_title("AdaDelta Optimization")
ax1.set_xlabel("Parameter (x)")
ax1.set_ylabel("Loss")
ax1.grid(True)

point, = ax1.plot([], [], 'ro', markersize=9)
path, = ax1.plot([], [], 'r--', alpha=0.6)

ax2.set_title("Loss Reduction")
ax2.set_xlabel("Iteration")
ax2.set_ylabel("Loss")
ax2.set_xlim(0, iterations)
ax2.set_ylim(0, max(loss_history) + 5)
ax2.grid(True)

loss_line, = ax2.plot([], [], 'b-', linewidth=2)
loss_point, = ax2.plot([], [], 'ro')

info = ax1.text(
    0.05, 0.95, "",
    transform=ax1.transAxes,
    verticalalignment="top",
    bbox=dict(facecolor="white", alpha=0.8)
)

# ------------------------------------------------
# STEP 5: Animation function
# ------------------------------------------------

def update(frame):

    current_x = x_history[frame]
    current_loss = loss_history[frame]

    # Update optimization point
    point.set_data([current_x], [current_loss])

    # Show movement path
    path.set_data(
        [-5] + x_history[:frame+1],
        [loss(-5)] + loss_history[:frame+1]
    )

    # Update loss graph
    loss_line.set_data(
        range(frame+1),
        loss_history[:frame+1]
    )

    loss_point.set_data(
        [frame],
        [current_loss]
    )

    info.set_text(
        f"Iteration: {frame+1}\n"
        f"x = {current_x:.4f}\n"
        f"Loss = {current_loss:.6f}"
    )

    return point, path, loss_line, loss_point, info


# ------------------------------------------------
# STEP 6: Run animation
# ------------------------------------------------

ani = FuncAnimation(
    fig,
    update,
    frames=iterations,
    interval=150,
    repeat=False,
    blit=False
)

plt.tight_layout()
# Run animation
ani = FuncAnimation(
    fig,
    update,
    frames=iterations,
    interval=150,
    repeat=False,
    blit=False
)

plt.tight_layout()

# Save animation
ani.save("adadelta_animation.gif", writer="pillow", fps=10)

# Save figure
plt.savefig("adadelta_graph.png", dpi=300)

plt.show()


