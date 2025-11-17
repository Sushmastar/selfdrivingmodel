import torch
import torch.nn as nn
import torch.optim as optim
import random
import numpy as np
from collections import deque

class QNetwork(nn.Module):
    def __init__(self, state_size, action_size):
        super(QNetwork, self).__init__()
        self.fc1 = nn.Linear(state_size, 64)
        self.fc2 = nn.Linear(64, 64)
        self.fc3 = nn.Linear(64, action_size)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)

class DQNAgent:
    def __init__(self, state_size, action_size, lr=1e-3, gamma=0.99, epsilon=1.0, epsilon_min=0.01, epsilon_decay=0.995):
        self.state_size = state_size
        self.action_size = action_size
        self.memory = deque(maxlen=5000)
        self.gamma = gamma
        self.epsilon = epsilon #explorations
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = QNetwork(state_size, action_size).to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.loss_fn = nn.MSELoss()

    #  replay
    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    # Choose action using epsilon-greedy
    def act(self, state):
        if np.random.rand() <= self.epsilon:#0 or 1
            return random.randrange(self.action_size) #randon action is performed like seeing wt happens of doing wt
        state = torch.FloatTensor(state).unsqueeze(0).to(self.device)#prepare state for nueral network
        with torch.no_grad():
            q_values = self.model(state)
        return torch.argmax(q_values).item()#returns highest q value

    # Train the Q-network using mini-batch from memory
    def replay(self, batch_size=64):
        if len(self.memory) < batch_size:
            return

        batch = random.sample(self.memory, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).unsqueeze(1).to(self.device)
        rewards = torch.FloatTensor(rewards).unsqueeze(1).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.FloatTensor(dones).unsqueeze(1).to(self.device)

        # Current Q-values
        q_values = self.model(states).gather(1, actions)

        # Target Q-values
        with torch.no_grad():
            next_q_values = self.model(next_states).max(1)[0].unsqueeze(1)
            target = rewards + self.gamma * next_q_values * (1 - dones)

        # Loss calculated
        loss = self.loss_fn(q_values, target)

        # Backpropagation
        self.optimizer.zero_grad() #updates weights hence clear out old
        loss.backward()#compute gradient using backpropogation
        self.optimizer.step()

        # Decrease exploration as model learns

        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
