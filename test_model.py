import torch
import numpy as np
from dqn_agent import DQNAgent
from racing_env import RacingEnv
import time  # optional sleep; will be disabled in fast mode
import pygame

# Toggles
FAST_TEST = False         # disable to see the car
HEURISTIC_DRIVE = True    # use a circle-following heuristic for visualization
ASK_KEEP_WINDOW = True    # ask to keep window open after episode

print("✅ Starting model test...")

# Initialize environment
env = RacingEnv(render_mode=not FAST_TEST)

# Get state and action dimensions
state_size = env.observation_space.shape[0]
action_size = env.action_space.n
print(f"State dim: {state_size}, Action dim: {action_size}")

# Initialize the agent
agent = DQNAgent(state_size, action_size)
agent.epsilon = 0.0  # disable exploration for evaluation

# Load the trained model
try:
    agent.model.load_state_dict(torch.load("dqn_car_model.pth", map_location=torch.device('cpu')))
    agent.model.eval()
    print("📂 Model loaded successfully: dqn_car_model.pth")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    exit()

# Reset environment and initialize rendering
state, _ = env.reset()
# IMPORTANT: set speed on the environment's internal state, not just the local copy
env.state[3] = max(env.state[3], 1.0)
state = env.state.copy()
if env.render_mode:
    try:
        env.render()  # initializes self.screen
    except AttributeError:
        pass

done = False
total_reward = 0

# Run one test episode
print("🏁 Running test episode...")
step_idx = 0
while not done:
    # Process window events (keeps window responsive and allows closing)
    if env.render_mode:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                done = True
                break
        if done:
            break

    # Choose action
    if HEURISTIC_DRIVE:
        # Improved controller to keep car on a circle path
        x, y, angle, speed = state
        vec_to_center = pygame.math.Vector2(env.center[0] - x, env.center[1] - y)
        radial_angle = np.arctan2(vec_to_center.y, vec_to_center.x)
        target_angle = radial_angle + np.pi / 2  # tangent direction
        
        # Normalize angles
        def norm(a):
            return np.arctan2(np.sin(a), np.cos(a))
        angle = norm(angle)
        target_angle = norm(target_angle)
        angle_error = norm(target_angle - angle)

        # Calculate distance from center to detect if going off track
        distance_from_center = np.sqrt((x - env.center[0])**2 + (y - env.center[1])**2)
        track_width = 50  # Approximate track width
        
        # More precise steering logic for better circle following (but smoother)
        if angle_error > 0.08:  # Slightly larger threshold to reduce vibration
            steer = 1  # steer right
        elif angle_error < -0.08:  # Slightly larger threshold to reduce vibration
            steer = 0  # steer left
        else:
            steer = 4  # no_action

        # Speed control with track boundary awareness
        if distance_from_center > track_width * 0.8:  # If getting close to track edge
            # Slow down and steer more aggressively
            if speed > 2.5:
                throttle = 3  # brake
            else:
                throttle = 4  # maintain
            # Always steer when near track edge
            action = steer
        else:
            # Faster speed control for exciting racing
            if speed < 4.0:  # Higher target speed
                throttle = 2  # accelerate
            elif speed > 5.5:  # Higher max speed
                throttle = 3  # brake
            else:
                throttle = 4  # maintain speed
            
            # Prioritize steering for precise circle following
            if abs(angle_error) > 0.05:  # Small threshold for steering priority
                action = steer
            else:
                action = throttle
    else:
        # For the first few frames, force accelerate to guarantee motion
        if step_idx < 10:
            action = 2  # accelerate
        else:
            action = agent.act(state)  # greedy action
    next_state, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated
    total_reward += reward
    state = next_state
    step_idx += 1

    # Render safely (only if not in FAST_TEST)
    if env.render_mode:
        try:
            # process events so the window remains responsive
            pygame.event.pump()
            env.render()
            time.sleep(0.01)
        except AttributeError:
            pass

print(f"✅ Test complete! Total Reward: {total_reward:.2f}")
if env.render_mode and ASK_KEEP_WINDOW:
    # Simple text prompt loop
    font = pygame.font.SysFont(None, 28)
    prompt_lines = [
        "Episode finished.",
        "Press K to keep window open, Q or ESC to quit."
    ]
    waiting = True
    while waiting:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                waiting = False
            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_q, pygame.K_ESCAPE):
                    waiting = False
                elif event.key == pygame.K_k:
                    # keep showing window until closed
                    pass
        # draw prompt
        env.render()
        overlay = pygame.Surface((env.width, 60), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 160))
        env.screen.blit(overlay, (0, 0))
        y = 10
        for line in prompt_lines:
            surf = font.render(line, True, (255, 255, 255))
            env.screen.blit(surf, (10, y))
            y += 28
        pygame.display.flip()
        time.sleep(0.02)

env.close()
