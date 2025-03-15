import numpy as np

class QLearningAgent:
    def __init__(self, n_states, n_actions, alpha=0.1, gamma=0.9, epsilon=0.2):
        self.q = np.zeros((n_states, n_actions))
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon

    def act(self, state):
        if np.random.rand() < self.epsilon:
            return np.random.randint(self.q.shape[1])
        return np.argmax(self.q[state])

    def update(self, s, a, r, s_):
        best_next = np.max(self.q[s_])
        self.q[s, a] += self.alpha * (r + self.gamma * best_next - self.q[s, a])

if __name__ == "__main__":
    agent = QLearningAgent(5, 2)
    for episode in range(10):
        s = np.random.randint(5)
        for t in range(5):
            a = agent.act(s)
            r = np.random.randn()
            s_ = np.random.randint(5)
            agent.update(s, a, r, s_)
    print("Q-table:\n", agent.q)
