import gymnasium as gym
import numpy as np
env = gym.make("FrozenLake-v1", is_slippery=True)
Q = np.zeros((env.observation_space.n, env.action_space.n))
alpha, gamma, eps = 0.1, 0.99, 1.0
for ep in range(10000):
 s, _ = env.reset()
done = False
while not done:
 a = env.action_space.sample() if np.random.rand() < eps else np.argmax(Q[s])
s2, r, term, trunc, _ = env.step(a)
Q[s, a] += alpha * (r + gamma * np.max(Q[s2]) * (not term) - Q[s, a])
s, done = s2, term or trunc
eps = max(0.01, eps * 0.9995)
wins = 0
for _ in range(1000):
 s, _ = env.reset()
done = False
while not done:
 s, r, term, trunc, _ = env.step(np.argmax(Q[s]))
done = term or trunc
wins += r
print("Success Rate:", wins / 1000 * 100, "%")
print("Q-Table:\n", Q)