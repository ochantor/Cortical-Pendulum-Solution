# Abstract Cortical Dimension: Inverted Pendulum (N+5, N+6, N+7, N+8) + Time Warp (Keys 1/2)
# By: Oscar Chang Ph.D. & Co-Designer

import matplotlib
matplotlib.use('TkAgg')

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Rectangle
import sys

# ============================================================
# CORTICAL SUBSTRATE PARAMETERS
# ============================================================
N = 25
ANGLES = np.linspace(0, 2 * np.pi, N, endpoint=False)
VECS = np.stack([np.cos(ANGLES), np.sin(ANGLES)], axis=1)
BASE_DT = 0.05
time_warp = 4.0

# Softmax relaxation (Amari mean-field sWTA)
ALPHA_N5, T_N5 = 0.50, 0.20
ALPHA_N6, T_N6 = 0.50, 0.20
ALPHA_N7, T_N7 = 0.55, 0.18
ALPHA_N8, T_N8 = 0.40, 0.22

def softmax_relax(activity, energies, alpha, temperature):
    e = energies - np.max(energies)
    weights = np.exp(e / temperature)
    target = weights / np.sum(weights)
    return (1.0 - alpha) * activity + alpha * target

def init_cortical_area(low, high):
    return np.ones(N) / N, [
        {
            "angle": ANGLES[k],
            "w": np.random.uniform(low, high),
            "explore": np.random.uniform(0, 0.01)
        }
        for k in range(N)
    ]

act_n5, cms_n5 = init_cortical_area(1.2, 1.6)
act_n6, cms_n6 = init_cortical_area(1.2, 1.6)
act_n7, cms_n7 = init_cortical_area(1.4, 1.8)
act_n8, cms_n8 = init_cortical_area(1.1, 1.4)

# Physics State
g = 9.81
L_pend = 1.0
m_pend = 0.2
M_cart = 1.0

cart_x = 0.0
cart_v = 0.0
pend_theta = 0.15
pend_omega = 0.0
drops = 0

brain = np.zeros((21, 21))

fig, (ax_phys, ax_cort) = plt.subplots(1, 2, figsize=(13, 6))
fig.patch.set_facecolor("#0a0a0a")

ax_phys.set_xlim(-1.6, 1.6)
ax_phys.set_ylim(-0.6, 1.4)
ax_phys.set_facecolor("#111111")
ax_phys.set_title("ABSTRACT NEST DIMENSION: INVERTED PENDULUM", color="cyan", fontsize=10)
ax_phys.axhline(-0.1, color="gray", linestyle="--", linewidth=1.5)
ax_phys.axvline(0.0, color="white", linestyle=":", alpha=0.25)

cart_patch = Rectangle((-0.2, -0.1), 0.4, 0.18, facecolor="orange", edgecolor="white")
ax_phys.add_patch(cart_patch)
pend_line, = ax_phys.plot([0, 0], [0, 1], color="lime", linewidth=4)
pend_bob, = ax_phys.plot([0], [1], "ro", markersize=11)

img = ax_cort.imshow(brain, vmin=0, vmax=0.75, cmap="inferno", interpolation="nearest")
ax_cort.set_title("FULL CORTEX ALLOCATION (N+5 ... N+8)", color="white", fontsize=10)
ax_cort.axis("off")

ax_cort.text(6.5, 4.3, "N+5 (Angle θ)", color="white", fontsize=8, ha="center",
             bbox=dict(boxstyle="round", facecolor="darkred", alpha=0.85))
ax_cort.text(14.5, 4.3, "N+6 (Omega ω)", color="white", fontsize=8, ha="center",
             bbox=dict(boxstyle="round", facecolor="darkblue", alpha=0.85))
ax_cort.text(6.5, 10.3, "N+7 (Phase θ+ω)", color="white", fontsize=8, ha="center",
             bbox=dict(boxstyle="round", facecolor="darkgreen", alpha=0.85))
ax_cort.text(14.5, 10.3, "N+8 (Rail Center)", color="white", fontsize=8, ha="center",
             bbox=dict(boxstyle="round", facecolor="purple", alpha=0.85))
ax_cort.text(10.5, 18.2, "[ Virgin Cortical Tissue Reserved for N+9 ... N+i ]",
             color="gray", fontsize=8, ha="center", style="italic")

info_text = ax_cort.text(
    0.03, 0.97, "", transform=ax_cort.transAxes, color="white", fontsize=8.5,
    verticalalignment="top", bbox=dict(boxstyle="round", facecolor="black", alpha=0.75)
)

def _blur5(v):
    p = np.pad(v.reshape(5, 5), 1, mode="constant")
    k = np.array([[0.06, 0.12, 0.06],
                  [0.12, 0.28, 0.12],
                  [0.06, 0.12, 0.06]])
    out = np.zeros((5, 5))
    for i in range(5):
        for j in range(5):
            out[i, j] = np.sum(p[i:i+3, j:j+3] * k)
    return out

def compute_area_motor(activity, cms, signal, alpha, temp, scale=1.0):
    target_angle = 0.0 if signal >= 0 else np.pi
    drive = np.tanh(abs(signal) * scale)
    energy_amp = 0.4 + 1.2 * drive

    angs = np.array([cm["angle"] for cm in cms])
    weights = np.array([cm["w"] for cm in cms])
    explore = np.array([cm["explore"] for cm in cms])

    energies = energy_amp * weights * np.cos(target_angle - angs) + explore * np.random.uniform(-1, 1, N)
    new_activity = softmax_relax(activity, energies, alpha, temp)
    motor_vec = new_activity @ VECS
    control_out = motor_vec[0] * np.tanh(abs(signal) * scale)
    return new_activity, control_out

def update(frame):
    global act_n5, act_n6, act_n7, act_n8
    global cart_x, cart_v, pend_theta, pend_omega, drops, brain

    DT = BASE_DT * time_warp

    act_n5, u_n5 = compute_area_motor(act_n5, cms_n5, pend_theta, ALPHA_N5, T_N5, scale=3.5)
    act_n6, u_n6 = compute_area_motor(act_n6, cms_n6, pend_omega, ALPHA_N6, T_N6, scale=2.0)
    
    phase_signal = 1.5 * pend_theta + 0.8 * pend_omega
    act_n7, u_n7 = compute_area_motor(act_n7, cms_n7, phase_signal, ALPHA_N7, T_N7, scale=3.0)

    rail_signal = 0.5 * cart_x + 0.4 * cart_v
    act_n8, u_n8 = compute_area_motor(act_n8, cms_n8, rail_signal, ALPHA_N8, T_N8, scale=1.2)

    cortical_force = np.clip(18.0 * u_n5 + 12.0 * u_n6 + 20.0 * u_n7 + 5.0 * u_n8, -30.0, 30.0)

    sub_steps = 5
    dt_sub = DT / sub_steps
    for _ in range(sub_steps):
        sin_th, cos_th = np.sin(pend_theta), np.cos(pend_theta)
        total_m = M_cart + m_pend
        net_force = cortical_force - 0.1 * cart_v
        temp = (net_force + m_pend * L_pend * (pend_omega ** 2) * sin_th) / total_m
        pend_alpha = (g * sin_th - cos_th * temp) / (L_pend * (4.0 / 3.0 - m_pend * (cos_th ** 2) / total_m))
        cart_a = temp - m_pend * L_pend * pend_alpha * cos_th / total_m

        cart_v += cart_a * dt_sub
        cart_x += cart_v * dt_sub
        pend_omega += pend_alpha * dt_sub
        pend_theta += pend_omega * dt_sub

    if abs(pend_theta) > np.pi / 2.0 or abs(cart_x) > 1.45:
        drops += 1
        pend_theta = np.random.choice([-1, 1]) * np.random.uniform(0.05, 0.15)
        pend_omega = 0.0
        cart_x = 0.0
        cart_v = 0.0

    brain *= 0.78
    brain[5:10, 4:9]    += _blur5(act_n5) * 0.9
    brain[5:10, 12:17]  += _blur5(act_n6) * 0.9
    brain[11:16, 4:9]   += _blur5(act_n7) * 0.9
    brain[11:16, 12:17] += _blur5(act_n8) * 0.9
    brain = np.clip(brain, 0, 0.75)

    cart_patch.set_xy((cart_x - 0.2, -0.1))
    bob_x = cart_x + L_pend * np.sin(pend_theta)
    bob_y = 0.08 + L_pend * np.cos(pend_theta)
    pend_line.set_data([cart_x, bob_x], [0.08, bob_y])
    pend_bob.set_data([bob_x], [bob_y])
    img.set_data(brain)

    info_text.set_text(
        f"TIME WARP: {time_warp:.2f}x [1=Slower, 2=Faster | SPACE=Push]\n"
        f"ANGLE (θ): {pend_theta:+.3f} rad\n"
        f"OMEGA (ω): {pend_omega:+.3f}\n"
        f"CART X:    {cart_x:+.3f} m\n"
        f"DROPS:     {drops}"
    )
    return cart_patch, pend_line, pend_bob, img, info_text

def on_key(event):
    global time_warp, pend_omega
    if event.key in ['2', 'right']:
        time_warp = min(4.0, time_warp + 0.25)
    elif event.key in ['1', 'left']:
        time_warp = max(0.25, time_warp - 0.25)
    elif event.key == ' ':
        pend_omega += np.random.choice([-1, 1]) * 1.2

fig.canvas.mpl_connect('key_press_event', on_key)

ani = FuncAnimation(fig, update, interval=25, blit=False, cache_frame_data=False)
plt.tight_layout()
plt.show()