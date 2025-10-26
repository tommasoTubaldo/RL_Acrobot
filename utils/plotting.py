import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.use("TkAgg")


def plot(thetas1, thetas2, omegas1, omegas2, torques, robot, dt, t_final):
    # Unwrap angles
    thetas1 = np.unwrap(thetas1)
    thetas2 = np.unwrap(thetas2)

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(6, 6))

    # Plot theta1 and theta2 on the first subplot
    ax1.plot(thetas1, label="ϑ1")
    ax1.plot(thetas2, label="ϑ2")
    ax1.set_ylabel("q [rad]")

    # Plot angular velocities on the second subplot
    ax2.plot(omegas1, label="ω1")
    ax2.plot(omegas2, label="ω2")
    ax2.set_ylabel("ω [rad/s]")

    # Plot torque on the third subplot
    ax3.plot(torques, label="Torque")
    ax3.set_ylabel("Torque [Nm]")
    ax3.set_xlabel("Time [s]")

    max_steps = int(t_final / dt) + 1
    for ax in [ax1, ax2, ax3]:
        # Set tick positions at every 100 time steps
        ax.set_xticks([i for i in range(0, max_steps, int(1 / dt))])
        # Convert time steps to seconds
        ax.set_xticklabels([i / (1 / dt) for i in range(0, max_steps, int(1 / dt))])
        ax.legend()
        ax.grid()

    ax3.get_legend().remove()

    fig.suptitle(f"{robot.capitalize()} swing-up and stabilisation")
    plt.tight_layout()
    plt.show()


def rewards_plot(rewards, robot, desired_reward, dt, t_final):
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.plot(rewards)
    max_steps = int(t_final / dt) + 1
    ax.set_ylabel("Reward")
    ax.set_xlabel("Time Step")
    ax.axhline(y=desired_reward, color="r", linestyle="--", label=f"Desired Reward")
    ax.set_xticks([i for i in range(0, max_steps, int(1 / dt))])
    ax.set_xticklabels([i / (1 / dt) for i in range(0, max_steps, int(1 / dt))])
    ax.grid()
    fig.suptitle(f"{robot.capitalize()} Rewards")
    plt.tight_layout()
    plt.show()


def energy_plot(kinetic_energy, potential_energy, robot, dt, t_final):
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.plot(kinetic_energy, label="Kinetic Energy")
    ax.plot(potential_energy, label="Potential Energy")
    max_steps = int(t_final / dt) + 1
    ax.set_ylabel("Energy [J]")
    ax.set_xlabel("Time")
    ax.set_xticks([i for i in range(0, max_steps, int(1 / dt))])
    ax.set_xticklabels([i / (1 / dt) for i in range(0, max_steps, int(1 / dt))])
    ax.legend()
    ax.grid()
    fig.suptitle(f"{robot.capitalize()} Energy")
    plt.show()
