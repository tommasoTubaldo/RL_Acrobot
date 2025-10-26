import sys

import cv2
import gymnasium as gym
import numpy as np
from tabulate import tabulate

from controller.energy_controller import EnergyController
from controller.lqr_controller import LQRController
from controller.point_pid_controller import PointPIDController
from model.model_parameters import model_parameters
from model.symbolic_plant import SymbolicDoublePendulum
from simulation.gym_env import DoublePendulumEnv, double_pendulum_dynamics_func
from simulation.simulation import Simulator
from utils.metrics import get_swingup_time
from utils.plotting import energy_plot, plot, rewards_plot
from utils.reset_functions import *

# MODEL SETTING
acrobot_flag = "--acrobot" in sys.argv
pendubot_flag = "--pendubot" in sys.argv

if (acrobot_flag and pendubot_flag) or not (acrobot_flag or pendubot_flag):
    print("You can only input either pendubot or acrobot")
    exit(1)


robot = "acrobot" if acrobot_flag else "pendubot"
print(f"---- Running baseline for {robot} ----")


max_velocity = 20.0
max_torque = 10.0
torque_limit = [max_torque, 0.0] if robot == "pendubot" else [0.0, max_torque]
active_act = 0 if robot == "pendubot" else 1
model_par_path = f"parameters/{robot}_parameters.yml"


# Model parameters
mpar = model_parameters(filepath=model_par_path)

print("Loading model parameters...")

if robot == "acrobot":
    # Simulation parameters
    dt = 0.01
    t_final = 5.0
    max_steps = int(t_final / dt)
    control_line = 0.48
    integrator = "runge_kutta"
    kp, kd, kv, ke = 0.396, 0.13, 0.21, 0.0
    Q = np.eye(4)
    R = np.eye(2)
    fps = 60

elif robot == "pendubot":
    # Simulation parameters
    dt = 0.001
    t_final = 5.0
    max_steps = int(t_final / dt)
    integrator = "runge_kutta"

    # Stabilisation mode settings
    control_line = 0.49
    omega1_threshold = 0.4
    omega2_threshold = 0.4

    # Set the initial controller for the pendubot
    # pendubot_initial_controllefr = "energy"
    pendubot_initial_controller = "PID"

    # Gains of the energy controller by X. Xin
    # kp, kd, kv, ke = np.array([0.3, 0.4, 0.11, 0.47])  # kinda works

    # Gains and parameters of the PID controller
    # The one below is to be used
    Kp, Kd, Ki = 13, 0.316, 0.0

    # LQR Costs
    Q = np.eye(4) * 1000
    R = np.eye(2)

    fps = 0.6 / dt

print(f"Simulation settings: dt = {dt}s, T = {t_final}s")


# learning environment parameters
state_representation = 2
obs_space = gym.spaces.Box(
    np.array([-1.0, -1.0, -1.0, -1.0]), np.array([1.0, 1.0, 1.0, 1.0])
)
act_space = gym.spaces.Box(np.array([-1]), np.array([1]))

plant = SymbolicDoublePendulum(model_pars=mpar)
simulator = Simulator(plant=plant, integrator_name=integrator)

# initialize double pendulum dynamics
dynamics_func = double_pendulum_dynamics_func(
    simulator=simulator,
    dt=dt,
    integrator=integrator,
    robot=robot,
    state_representation=state_representation,
    max_velocity=max_velocity,
    torque_limit=torque_limit,
)

### Saving settings
save_video = "--save_video" in sys.argv
render_mode = "rgb_array" if save_video else "human"


if save_video:
    video_path = f"{robot}_baseline.mp4"
    print(f"Saving video as {video_path}")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(video_path, fourcc, fps, (400, 400))

print("Creating environment...")
env = DoublePendulumEnv(
    dynamics_func=dynamics_func,
    reset_func=zero_reset_func,
    obs_space=obs_space,
    act_space=act_space,
    max_episode_steps=max_steps,
    mode=render_mode,
    terminates=False,
    render_fps=fps,
)

done, truncated = False, False
torques, thetas1, thetas2, omegas1, omegas2 = [], [], [], [], []

goal = [np.pi, 0.0, 0.0, 0.0]

if robot == "acrobot":
    controller1 = EnergyController(robot=robot, model_pars=mpar)
    controller1.set_parameters(kp=kp, kd=kd, kv=kv, ke=ke)
    controller1.set_goal(goal)

elif robot == "pendubot":
    # Only for some tests
    if pendubot_initial_controller == "energy":
        controller1 = EnergyController(robot=robot, model_pars=mpar)
        controller1.set_parameters(kp=kp, kd=kd, kv=kv, ke=ke)
        controller1.set_goal(goal)
    elif pendubot_initial_controller == "PID":
        controller1 = PointPIDController(torque_limit=torque_limit, dt=dt)
        controller1.set_parameters(Kp=Kp, Kd=Kd, Ki=Ki)

controller1.init()
print(f"Setting initial controller for the {robot}")

# Set second controller for stabilisation
controller2 = LQRController(model_pars=mpar)
controller2.set_goal(goal)
controller2.set_cost_matrices(Q=Q, R=R)
controller2.set_parameters(failure_value=0.0, cost_to_go_cut=1e5)
controller2.init()
print("Initialised second controller")


obs, _ = env.reset()
i = 0
obs[0] += 0.1

stabilisation_mode = False
active_controller = 0
T = []
X = []
t = 0
kinetic_energy_vals, potential_energy_vals = [], []
rewards = []

while not (done or truncated):
    if save_video:
        frame = env.render()
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        out.write(frame_bgr)
    else:
        env.render()

    T.append(t)
    x = dynamics_func.unscale_state(obs)
    y2 = env.y[1]

    theta1, theta2, omega1, omega2 = x
    X.append(list(x))
    if robot == "acrobot":
        if not stabilisation_mode:
            if y2 < control_line:
                active_controller = 0
                u = controller1.get_control_output(x)
            else:
                stabilisation_mode = True
                active_controller = 1
                u = controller2.get_control_output(x)
        else:
            u = controller2.get_control_output(x)

    elif robot == "pendubot":
        if not stabilisation_mode:
            if (
                y2 > control_line
                and np.abs(omega1) < omega1_threshold
                and np.abs(omega2) < omega2_threshold
            ):
                stabilisation_mode = True
                active_controller = 1
                print(x, y2)
                u = controller2.get_control_output(x)
            else:
                active_controller = 0  # to change
                u = controller1.get_control_output(x)
        else:
            u = controller2.get_control_output(x)

    obs, reward, done, truncated, _ = env.step(
        (np.array(u[active_act] / max_torque, dtype=np.float32), None)
    )

    # Save data for plotting
    thetas1.append(theta1)
    thetas2.append(theta2)
    omegas1.append(omega1)
    omegas2.append(omega2)

    tau = np.round(u[active_act], 2)
    rewards.append(reward)
    kinetic_energy_vals.append(plant.kinetic_energy(x))
    potential_energy_vals.append(plant.potential_energy(x))
    torques.append(tau)

    omega = np.round([omega1, omega2], 2)
    r = np.round(reward, 2)

    if active_controller == 0:
        if robot == "acrobot":
            controller_name = "PID"
        elif robot == "pendubot":
            controller_name = pendubot_initial_controller
    elif active_controller == 1:
        controller_name = "LQR"

    data = [
        ["Step", "Torque τ [Nm]", "End Effector Height [m]", "Active Controller"],
        [i, tau, y2, controller_name],
    ]

    # Display data in tabular format
    print(tabulate(data, headers="firstrow"))
    print("")

    t = i * dt
    i += 1


if save_video:
    out.release()

env.close()

plot(thetas1, thetas2, omegas1, omegas2, torques, robot, dt, t_final)

rewards_plot(rewards, robot, env.max_V + 8, dt, t_final)
energy_plot(kinetic_energy_vals, potential_energy_vals, robot, dt, t_final)
print(
    f"Swingup time: {get_swingup_time(T, np.array(X), mpar=mpar, has_to_stay=True, height=0.95)}s"
)
