
import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim

import random
import csv
import os

from collections import deque


# ==========================================
# 1. CONFIGURACION
# ==========================================

ENV_NAME = "LunarLander-v3"

EPISODES = 600

GAMMA = 0.99
LEARNING_RATE = 0.001

BATCH_SIZE = 64
MEMORY_SIZE = 50000

EPSILON = 1.0
EPSILON_MIN = 0.02
EPSILON_DECAY = 0.995

TARGET_UPDATE = 10
WARMUP_STEPS = 1000

SEED = 0

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

os.makedirs("resultados_reto3", exist_ok=True)

print("Dispositivo:", DEVICE)


# ==========================================
# 2. CONTROL DE SEMILLAS
# ==========================================

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(seed)


# ==========================================
# 3. RED NEURONAL Q-NETWORK
# ==========================================

class QNetwork(nn.Module):

    def __init__(self, state_dim, action_dim):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(state_dim, 128),
            nn.ReLU(),

            nn.Linear(128, 128),
            nn.ReLU(),

            nn.Linear(128, action_dim)

        )

    def forward(self, state):

        return self.network(state)


# ==========================================
# 4. EXPERIENCE REPLAY
# ==========================================

class ReplayBuffer:

    def __init__(self, capacity):

        self.memory = deque(
            maxlen=capacity
        )

    def add(
        self,
        state,
        action,
        reward,
        next_state,
        terminated
    ):

        self.memory.append((
            state,
            action,
            reward,
            next_state,
            terminated
        ))

    def sample(self, batch_size):

        batch = random.sample(
            self.memory,
            batch_size
        )

        states, actions, rewards, next_states, dones = zip(
            *batch
        )

        states = torch.tensor(
            np.array(states),
            dtype=torch.float32,
            device=DEVICE
        )

        actions = torch.tensor(
            actions,
            dtype=torch.int64,
            device=DEVICE
        ).unsqueeze(1)

        rewards = torch.tensor(
            rewards,
            dtype=torch.float32,
            device=DEVICE
        ).unsqueeze(1)

        next_states = torch.tensor(
            np.array(next_states),
            dtype=torch.float32,
            device=DEVICE
        )

        dones = torch.tensor(
            dones,
            dtype=torch.float32,
            device=DEVICE
        ).unsqueeze(1)

        return (
            states,
            actions,
            rewards,
            next_states,
            dones
        )

    def __len__(self):

        return len(self.memory)


# ==========================================
# 5. ENTRENAMIENTO DQN / DOUBLE DQN
# ==========================================

def train(algorithm):

    set_seed(SEED)

    env = gym.make(ENV_NAME)

    env.action_space.seed(SEED)

    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    # Red principal

    policy_net = QNetwork(
        state_dim,
        action_dim
    ).to(DEVICE)

    # Red objetivo

    target_net = QNetwork(
        state_dim,
        action_dim
    ).to(DEVICE)

    target_net.load_state_dict(
        policy_net.state_dict()
    )

    target_net.eval()

    optimizer = optim.Adam(
        policy_net.parameters(),
        lr=LEARNING_RATE
    )

    memory = ReplayBuffer(
        MEMORY_SIZE
    )

    loss_function = nn.SmoothL1Loss()

    epsilon = EPSILON

    rewards_history = []
    q_values_history = []
    losses_history = []

    total_steps = 0

    # ======================================
    # 6. BUCLE DE EPISODIOS
    # ======================================

    for episode in range(EPISODES):

        if episode == 0:

            state, _ = env.reset(seed=SEED)

        else:

            state, _ = env.reset()

        episode_reward = 0

        episode_q_values = []
        episode_losses = []

        terminated = False
        truncated = False

        while not (terminated or truncated):

            # ----------------------------------
            # POLITICA EPSILON-GREEDY
            # ----------------------------------

            if random.random() < epsilon:

                action = env.action_space.sample()

            else:

                with torch.no_grad():

                    state_tensor = torch.tensor(
                        state,
                        dtype=torch.float32,
                        device=DEVICE
                    ).unsqueeze(0)

                    q_values = policy_net(
                        state_tensor
                    )

                    action = torch.argmax(
                        q_values,
                        dim=1
                    ).item()

            # ----------------------------------
            # INTERACCION CON EL ENTORNO
            # ----------------------------------

            next_state, reward, terminated, truncated, _ = (
                env.step(action)
            )

            memory.add(
                state,
                action,
                reward,
                next_state,
                terminated
            )

            state = next_state

            episode_reward += reward
            total_steps += 1

            # ----------------------------------
            # ENTRENAMIENTO DE LA RED
            # ----------------------------------

            if len(memory) >= max(
                BATCH_SIZE,
                WARMUP_STEPS
            ):

                (
                    states,
                    actions,
                    rewards,
                    next_states,
                    dones
                ) = memory.sample(BATCH_SIZE)

                # Q actual

                current_q = policy_net(
                    states
                ).gather(
                    1,
                    actions
                )

                # ==================================
                # CALCULO DEL OBJETIVO TD
                # ==================================

                with torch.no_grad():

                    if algorithm == "DQN":

                        # DQN ESTANDAR
                        # Selecciona y evalua usando target_net

                        next_q_values = target_net(
                            next_states
                        )

                        max_next_q = next_q_values.max(
                            dim=1,
                            keepdim=True
                        )[0]

                    elif algorithm == "DoubleDQN":

                        # DOUBLE DQN
                        # policy_net selecciona la accion

                        next_actions = policy_net(
                            next_states
                        ).argmax(
                            dim=1,
                            keepdim=True
                        )

                        # target_net evalua esa accion

                        max_next_q = target_net(
                            next_states
                        ).gather(
                            1,
                            next_actions
                        )

                    # Objetivo TD

                    target_q = (
                        rewards
                        + GAMMA * max_next_q * (1 - dones)
                    )

                # ----------------------------------
                # FUNCION DE PERDIDA
                # ----------------------------------

                loss = loss_function(
                    current_q,
                    target_q
                )

                optimizer.zero_grad()

                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    policy_net.parameters(),
                    10.0
                )

                optimizer.step()

                episode_losses.append(
                    loss.item()
                )

                # ----------------------------------
                # REGISTRO DE VALORES Q
                # ----------------------------------

                with torch.no_grad():

                    predicted_q = policy_net(
                        states
                    )

                    mean_max_q = predicted_q.max(
                        dim=1
                    )[0].mean().item()

                    episode_q_values.append(
                        mean_max_q
                    )

        # ======================================
        # 7. ACTUALIZACION DE EPSILON
        # ======================================

        epsilon = max(
            EPSILON_MIN,
            epsilon * EPSILON_DECAY
        )

        # ======================================
        # 8. ACTUALIZACION TARGET NETWORK
        # ======================================

        if (episode + 1) % TARGET_UPDATE == 0:

            target_net.load_state_dict(
                policy_net.state_dict()
            )

        # ======================================
        # 9. REGISTRO DE RESULTADOS
        # ======================================

        rewards_history.append(
            episode_reward
        )

        mean_q = (
            np.mean(episode_q_values)
            if episode_q_values
            else np.nan
        )

        mean_loss = (
            np.mean(episode_losses)
            if episode_losses
            else np.nan
        )

        q_values_history.append(mean_q)
        losses_history.append(mean_loss)

        if (episode + 1) % 25 == 0:

            recent_reward = np.mean(
                rewards_history[-25:]
            )

            print(
                f"{algorithm} | "
                f"Episodio {episode + 1}/{EPISODES} | "
                f"Recompensa media: {recent_reward:.2f} | "
                f"Valor Q: {mean_q:.3f} | "
                f"Loss: {mean_loss:.4f} | "
                f"Epsilon: {epsilon:.3f}"
            )

    env.close()

    return (
        rewards_history,
        q_values_history,
        losses_history
    )


# ==========================================
# 10. EJECUTAR DQN
# ==========================================

print("\n==========================")
print("ENTRENAMIENTO DQN")
print("==========================")

dqn_rewards, dqn_q, dqn_losses = train(
    "DQN"
)


# ==========================================
# 11. EJECUTAR DOUBLE DQN
# ==========================================

print("\n==========================")
print("ENTRENAMIENTO DOUBLE DQN")
print("==========================")

ddqn_rewards, ddqn_q, ddqn_losses = train(
    "DoubleDQN"
)


# ==========================================
# 12. GUARDAR RESULTADOS CSV
# ==========================================

with open(
    "resultados_reto3/comparacion.csv",
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "Episodio",
        "DQN_Recompensa",
        "DoubleDQN_Recompensa",
        "DQN_Valor_Q",
        "DoubleDQN_Valor_Q",
        "DQN_Loss",
        "DoubleDQN_Loss"
    ])

    for i in range(EPISODES):

        writer.writerow([
            i + 1,
            dqn_rewards[i],
            ddqn_rewards[i],
            dqn_q[i],
            ddqn_q[i],
            dqn_losses[i],
            ddqn_losses[i]
        ])


# ==========================================
# 13. PROMEDIO MOVIL
# ==========================================

def moving_average(data, window=25):

    return np.convolve(
        data,
        np.ones(window) / window,
        mode="valid"
    )


# ==========================================
# 14. GRAFICA DE RECOMPENSAS
# ==========================================

plt.figure(figsize=(10, 5))

plt.plot(
    moving_average(dqn_rewards),
    label="DQN"
)

plt.plot(
    moving_average(ddqn_rewards),
    label="Double DQN"
)

plt.title(
    "Comparacion de recompensas: DQN vs Double DQN"
)

plt.xlabel("Episodios")
plt.ylabel("Recompensa media movil")

plt.legend()
plt.grid()

plt.savefig(
    "resultados_reto3/comparacion_recompensas.png",
    dpi=150
)

plt.show()


# ==========================================
# 15. GRAFICA DE VALORES Q
# ==========================================

plt.figure(figsize=(10, 5))

plt.plot(
    dqn_q,
    label="DQN"
)

plt.plot(
    ddqn_q,
    label="Double DQN"
)

plt.title(
    "Comparacion del promedio de valores Q"
)

plt.xlabel("Episodios")
plt.ylabel("Promedio de max Q(s,a)")

plt.legend()
plt.grid()

plt.savefig(
    "resultados_reto3/comparacion_valores_q.png",
    dpi=150
)

plt.show()


# ==========================================
# 16. GRAFICA DE PERDIDA
# ==========================================

plt.figure(figsize=(10, 5))

plt.plot(
    dqn_losses,
    label="DQN"
)

plt.plot(
    ddqn_losses,
    label="Double DQN"
)

plt.title(
    "Comparacion de perdida durante entrenamiento"
)

plt.xlabel("Episodios")
plt.ylabel("Loss")

plt.legend()
plt.grid()

plt.savefig(
    "resultados_reto3/comparacion_loss.png",
    dpi=150
)

plt.show()


# ==========================================
# 17. RESUMEN FINAL
# ==========================================

print("\n==============================")
print("RESUMEN FINAL")
print("==============================")

print(
    "DQN - Recompensa ultimos 25:",
    np.mean(dqn_rewards[-25:])
)

print(
    "Double DQN - Recompensa ultimos 25:",
    np.mean(ddqn_rewards[-25:])
)

print(
    "DQN - Valor Q promedio:",
    np.nanmean(dqn_q)
)

print(
    "Double DQN - Valor Q promedio:",
    np.nanmean(ddqn_q)
)

print("\nExperimentos finalizados.")
