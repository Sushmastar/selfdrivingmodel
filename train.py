import torch
import numpy as np
from racing_env import RacingEnv
from dqn_agent import DQNAgent


EPISODES = 5000       # Total training episodes
MAX_STEPS = 500       # Steps per episode
BATCH_SIZE = 64
UPDATE_EVERY = 4      # Train network every 4 steps


# Initialize environment and agent
env = RacingEnv(render_mode=False)
state_size = env.observation_space.shape[0]
action_size = env.action_space.n

agent = DQNAgent(state_size, action_size)


# Training loop

for episode in range(1, EPISODES + 1):
    state, _ = env.reset()
    state[3] = 1.0  # start moving
    total_reward = 0
    done = False

    for step in range(MAX_STEPS):
        # Kickstart motion for stability during early steps or low speed
        if step < 10 or state[3] < 0.5:
            action = 2  # accelerate
        else:
            action = agent.act(state)  # epsilon-greedy
        next_state, env_reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        
        # Use environment's reward and add a tiny incentive for moving
        x, y, angle, speed = next_state
        reward = env_reward + speed * 0.02

    
        # Remember and replay
        agent.remember(state, action, reward, next_state, done)
        state = next_state
        total_reward += reward

        if step % UPDATE_EVERY == 0:
            agent.replay(BATCH_SIZE)

        if done:
            break

    print(f"Episode: {episode}, Reward: {total_reward:.2f}, Epsilon: {agent.epsilon:.3f}")

# Save model
torch.save(agent.model.state_dict(), "dqn_car_model.pth")
print(" Training complete! Model saved as dqn_car_model.pth")
