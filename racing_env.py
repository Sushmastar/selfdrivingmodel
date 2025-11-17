import gymnasium as gym
import numpy as np
import pygame

# Custom racing environment
class RacingEnv(gym.Env):
    def __init__(self, render_mode=False):
        super(RacingEnv, self).__init__()
        self.render_mode = render_mode

        # Car and track setup
        self.width = 800
        self.height = 600
        self.car_size = 10
        self.track_radius = 200
        self.center = np.array([self.width // 2, self.height // 2])

        # State: [x, y, angle, speed]
        self.state = np.zeros(4, dtype=np.float32)#position ,angle,agular velocity

        # Action space: [steer_left, steer_right, accelerate, brake, no_action]
        self.action_space = gym.spaces.Discrete(5)

        # Observation space (position, angle, speed)
        self.observation_space = gym.spaces.Box(
            low=np.array([0, 0, -np.pi, 0], dtype=np.float32),
            high=np.array([self.width, self.height, np.pi, 10], dtype=np.float32)
        )

        # Pygame setup if rendering
        if self.render_mode:
            pygame.init()
            self.screen = pygame.display.set_mode((self.width, self.height))
            pygame.display.set_caption("🏎️ AI Racing Car - Enhanced Visuals")
            self.clock = pygame.time.Clock()
            
            # Enhanced visual elements
            self.font = pygame.font.Font(None, 36)
            self.small_font = pygame.font.Font(None, 24)
            self.trail_points = []  # For car trail effect
            self.max_trail_length = 50

        self.reset()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        # Start at rightmost point of track, facing upward (tangent direction)
        self.state = np.array([
            self.center[0] + self.track_radius,  # x
            self.center[1],                      # y
            np.pi / 2,                           # facing upward (tangent)
            0.0                                  # start at rest
        ], dtype=np.float32)
        self.steps = 0
        self.trail_points = []  # Reset trail
        
        # Racing statistics
        self.lap_count = 0
        self.lap_start_time = 0
        self.current_lap_time = 0
        self.best_lap_time = float('inf')
        self.total_time = 0
        self.last_checkpoint_angle = 0  # Track progress around circle
        
        # AI opponent cars
        self.ai_cars = []
        self.init_ai_cars()
        
        return self.state, {}

    def init_ai_cars(self):
        """Initialize AI opponent cars with different colors and strategies"""
        # Create 3 AI cars with different starting positions and colors
        ai_cars_data = [
            {"color": (0, 100, 255), "offset": 0.3, "speed_factor": 0.8, "name": "Blue"},
            {"color": (255, 100, 0), "offset": 0.6, "speed_factor": 0.9, "name": "Orange"}, 
            {"color": (100, 255, 0), "offset": 0.9, "speed_factor": 0.85, "name": "Green"}
        ]
        
        for i, car_data in enumerate(ai_cars_data):
            # Position cars at different angles around the track
            angle_offset = car_data["offset"] * 2 * np.pi
            x = self.center[0] + self.track_radius * np.cos(angle_offset)
            y = self.center[1] + self.track_radius * np.sin(angle_offset)
            
            ai_car = {
                "x": x,
                "y": y, 
                "angle": angle_offset + np.pi/2,  # Face tangent direction
                "speed": 2.0 + i * 0.5,  # Different starting speeds
                "color": car_data["color"],
                "speed_factor": car_data["speed_factor"],
                "name": car_data["name"],
                "lap_count": 0,
                "last_angle": angle_offset,
                "offset": car_data["offset"]  # Add missing offset key
            }
            self.ai_cars.append(ai_car)

    def update_ai_cars(self):
        """Update AI car positions using simple circle-following logic"""
        for car in self.ai_cars:
            # Simple AI: follow the track at different speeds
            x, y, angle, speed = car["x"], car["y"], car["angle"], car["speed"]
            
            # Calculate vector to center
            vec_to_center = np.array([self.center[0] - x, self.center[1] - y])
            radial_angle = np.arctan2(vec_to_center[1], vec_to_center[0])
            target_angle = radial_angle + np.pi / 2  # Tangent direction
            
            # Normalize angles
            def norm_angle(a):
                return np.arctan2(np.sin(a), np.cos(a))
            
            angle = norm_angle(angle)
            target_angle = norm_angle(target_angle)
            angle_error = norm_angle(target_angle - angle)
            
            # Simple steering logic
            if angle_error > 0.1:
                angle += 0.05 * car["speed_factor"]  # Steer right
            elif angle_error < -0.1:
                angle -= 0.05 * car["speed_factor"]  # Steer left
            
            # Speed control - vary speed slightly
            speed = 3.0 + 1.5 * car["speed_factor"] + 0.5 * np.sin(self.steps * 0.01 + car["offset"] * 10)
            
            # Update position
            x += speed * np.cos(angle)
            y += speed * np.sin(angle)
            
            # Update car data
            car["x"] = x
            car["y"] = y
            car["angle"] = angle
            car["speed"] = speed
            
            # Simple lap counting for AI cars
            current_angle = np.arctan2(y - self.center[1], x - self.center[0])
            angle_diff = current_angle - car["last_angle"]
            if angle_diff > np.pi:
                angle_diff -= 2 * np.pi
            elif angle_diff < -np.pi:
                angle_diff += 2 * np.pi
                
            if abs(angle_diff) > np.pi and self.steps > 100:
                car["lap_count"] += 1
                car["last_angle"] = current_angle

    def step(self, action):
        x, y, angle, speed = self.state

        # Action effects
        if action == 0:  # steer left
            angle -= 0.1  # Original steering sensitivity
        elif action == 1:  # steer right
            angle += 0.1  # Original steering sensitivity
        elif action == 2:  # accelerate
            speed = min(speed + 0.5, 15)  # Good acceleration and max speed
        elif action == 3:  # brake
            speed = max(speed - 0.3, 0)  # Good braking

        # Normalize angle to [-π, π] to prevent overflow
        angle = np.arctan2(np.sin(angle), np.cos(angle))

        # Update position based on direction and speed
        x += speed * np.cos(angle)
        y += speed * np.sin(angle)
        self.state = np.array([x, y, angle, speed], dtype=np.float32)
        
        # No trail effect - clean car movement

        # Compute distance from track center
        dist_from_center = np.linalg.norm(self.center - np.array([x, y]))

        # Reward: higher when close to ideal track radius
        dist_error = abs(dist_from_center - self.track_radius)
        reward = 1.0 - (dist_error / self.track_radius) * 0.5
        reward = max(-0.2, reward)  # avoid large penalties
        reward += speed * 0.05      # small incentive for moving

        if speed < 0.1:
            reward -= 0.1  # discourage standing still

        # Lap counting logic
        import time
        current_time = time.time()
        
        # Calculate current angle around the circle
        car_vector = np.array([x, y]) - self.center
        current_angle = np.arctan2(car_vector[1], car_vector[0])
        
        # Check for lap completion (crossing the starting line)
        angle_diff = current_angle - self.last_checkpoint_angle
        if angle_diff > np.pi:
            angle_diff -= 2 * np.pi
        elif angle_diff < -np.pi:
            angle_diff += 2 * np.pi
            
        # If we've completed a full circle (crossed starting line)
        if abs(angle_diff) > np.pi and self.steps > 100:  # Prevent false lap at start
            self.lap_count += 1
            if self.lap_count > 1:  # Not the first lap
                self.current_lap_time = current_time - self.lap_start_time
                if self.current_lap_time < self.best_lap_time:
                    self.best_lap_time = self.current_lap_time
            self.lap_start_time = current_time
            self.last_checkpoint_angle = current_angle
        
        self.total_time = current_time - self.lap_start_time
        
        # Termination condition
        done = dist_from_center > self.track_radius + 50
        self.steps += 1
        if self.steps > 2000:  # Increased for longer races
            done = True

        # Update AI cars
        self.update_ai_cars()

        # Render visualization if enabled
        if self.render_mode:
            self.render()

        return self.state, reward, done, False, {}

    def render(self):
        # Beautiful sky gradient background
        for y in range(self.height):
            sky_blue = int(30 + (y / self.height) * 40)
            pygame.draw.line(self.screen, (sky_blue, sky_blue + 20, sky_blue + 40), 
                           (0, y), (self.width, y))
        
        # Draw realistic track with multiple layers
        # Grass area outside track
        pygame.draw.circle(self.screen, (34, 139, 34), self.center, self.track_radius + 50, 0)
        
        # Track barriers (concrete barriers)
        pygame.draw.circle(self.screen, (100, 100, 100), self.center, self.track_radius + 35, 8)
        pygame.draw.circle(self.screen, (80, 80, 80), self.center, self.track_radius + 30, 0)
        
        # Main track surface (asphalt)
        pygame.draw.circle(self.screen, (60, 60, 60), self.center, self.track_radius, 0)
        
        # Track center line (white dashed)
        for i in range(0, 360, 15):
            angle_rad = np.radians(i)
            start_x = self.center[0] + (self.track_radius - 5) * np.cos(angle_rad)
            start_y = self.center[1] + (self.track_radius - 5) * np.sin(angle_rad)
            end_x = self.center[0] + (self.track_radius + 5) * np.cos(angle_rad)
            end_y = self.center[1] + (self.track_radius + 5) * np.sin(angle_rad)
            pygame.draw.line(self.screen, (255, 255, 255), (start_x, start_y), (end_x, end_y), 2)
        
        # Track edge lines
        pygame.draw.circle(self.screen, (255, 255, 255), self.center, self.track_radius - 25, 3)
        pygame.draw.circle(self.screen, (255, 255, 255), self.center, self.track_radius + 25, 3)
        
        # Realistic car design
        x, y, angle, speed = self.state
        cos_a, sin_a = np.cos(angle), np.sin(angle)
        
        # Car dimensions
        car_length = 30
        car_width = 16
        
        # Car body (main chassis)
        front_left = (x + car_length/2 * cos_a - car_width/2 * sin_a, 
                     y + car_length/2 * sin_a + car_width/2 * cos_a)
        front_right = (x + car_length/2 * cos_a + car_width/2 * sin_a, 
                      y + car_length/2 * sin_a - car_width/2 * cos_a)
        back_left = (x - car_length/2 * cos_a - car_width/2 * sin_a, 
                    y - car_length/2 * sin_a + car_width/2 * cos_a)
        back_right = (x - car_length/2 * cos_a + car_width/2 * sin_a, 
                     y - car_length/2 * sin_a - car_width/2 * cos_a)
        
        # Main car body (red racing car)
        car_points = [front_left, front_right, back_right, back_left]
        pygame.draw.polygon(self.screen, (220, 20, 20), car_points)
        pygame.draw.polygon(self.screen, (180, 10, 10), car_points, 2)
        
        # Car windows (dark blue)
        window_length = car_length * 0.6
        window_width = car_width * 0.7
        window_front_left = (x + window_length/2 * cos_a - window_width/2 * sin_a, 
                           y + window_length/2 * sin_a + window_width/2 * cos_a)
        window_front_right = (x + window_length/2 * cos_a + window_width/2 * sin_a, 
                            y + window_length/2 * sin_a - window_width/2 * cos_a)
        window_back_left = (x - window_length/2 * cos_a - window_width/2 * sin_a, 
                          y - window_length/2 * sin_a + window_width/2 * cos_a)
        window_back_right = (x - window_length/2 * cos_a + window_width/2 * sin_a, 
                           y - window_length/2 * sin_a - window_width/2 * cos_a)
        
        window_points = [window_front_left, window_front_right, window_back_right, window_back_left]
        pygame.draw.polygon(self.screen, (20, 40, 80), window_points)
        
        # Headlights (bright white)
        headlight_left = (x + car_length/2 * cos_a - car_width/3 * sin_a, 
                         y + car_length/2 * sin_a + car_width/3 * cos_a)
        headlight_right = (x + car_length/2 * cos_a + car_width/3 * sin_a, 
                          y + car_length/2 * sin_a - car_width/3 * cos_a)
        pygame.draw.circle(self.screen, (255, 255, 255), headlight_left, 3)
        pygame.draw.circle(self.screen, (255, 255, 255), headlight_right, 3)
        
        # Taillights (red)
        taillight_left = (x - car_length/2 * cos_a - car_width/3 * sin_a, 
                         y - car_length/2 * sin_a + car_width/3 * cos_a)
        taillight_right = (x - car_length/2 * cos_a + car_width/3 * sin_a, 
                          y - car_length/2 * sin_a - car_width/3 * cos_a)
        pygame.draw.circle(self.screen, (255, 50, 50), taillight_left, 2)
        pygame.draw.circle(self.screen, (255, 50, 50), taillight_right, 2)
        
        # Wheels (black circles)
        wheel_radius = 4
        front_wheel_left = (x + car_length/3 * cos_a - car_width/2 * sin_a, 
                           y + car_length/3 * sin_a + car_width/2 * cos_a)
        front_wheel_right = (x + car_length/3 * cos_a + car_width/2 * sin_a, 
                            y + car_length/3 * sin_a - car_width/2 * cos_a)
        back_wheel_left = (x - car_length/3 * cos_a - car_width/2 * sin_a, 
                          y - car_length/3 * sin_a + car_width/2 * cos_a)
        back_wheel_right = (x - car_length/3 * cos_a + car_width/2 * sin_a, 
                           y - car_length/3 * sin_a - car_width/2 * cos_a)
        
        pygame.draw.circle(self.screen, (20, 20, 20), front_wheel_left, wheel_radius)
        pygame.draw.circle(self.screen, (20, 20, 20), front_wheel_right, wheel_radius)
        pygame.draw.circle(self.screen, (20, 20, 20), back_wheel_left, wheel_radius)
        pygame.draw.circle(self.screen, (20, 20, 20), back_wheel_right, wheel_radius)
        
        # Speed indicator (small dot with color coding)
        speed_color = (0, 255, 0) if speed > 5 else (255, 255, 0) if speed > 2 else (255, 100, 100)
        pygame.draw.circle(self.screen, speed_color, (int(x), int(y)), 2)
        
        # Render AI opponent cars
        for car in self.ai_cars:
            ai_x, ai_y, ai_angle, ai_speed = car["x"], car["y"], car["angle"], car["speed"]
            ai_cos_a, ai_sin_a = np.cos(ai_angle), np.sin(ai_angle)
            
            # AI car body (smaller than player car)
            ai_car_length = 20
            ai_car_width = 12
            
            # AI car body points
            ai_front_left = (ai_x + ai_car_length/2 * ai_cos_a - ai_car_width/2 * ai_sin_a, 
                           ai_y + ai_car_length/2 * ai_sin_a + ai_car_width/2 * ai_cos_a)
            ai_front_right = (ai_x + ai_car_length/2 * ai_cos_a + ai_car_width/2 * ai_sin_a, 
                            ai_y + ai_car_length/2 * ai_sin_a - ai_car_width/2 * ai_cos_a)
            ai_back_left = (ai_x - ai_car_length/2 * ai_cos_a - ai_car_width/2 * ai_sin_a, 
                          ai_y - ai_car_length/2 * ai_sin_a + ai_car_width/2 * ai_cos_a)
            ai_back_right = (ai_x - ai_car_length/2 * ai_cos_a + ai_car_width/2 * ai_sin_a, 
                           ai_y - ai_car_length/2 * ai_sin_a - ai_car_width/2 * ai_cos_a)
            
            # Draw AI car body
            ai_car_points = [ai_front_left, ai_front_right, ai_back_right, ai_back_left]
            pygame.draw.polygon(self.screen, car["color"], ai_car_points)
            pygame.draw.polygon(self.screen, (car["color"][0]//2, car["color"][1]//2, car["color"][2]//2), ai_car_points, 2)
            
            # AI car headlights
            ai_headlight_left = (ai_x + ai_car_length/2 * ai_cos_a - ai_car_width/3 * ai_sin_a, 
                               ai_y + ai_car_length/2 * ai_sin_a + ai_car_width/3 * ai_cos_a)
            ai_headlight_right = (ai_x + ai_car_length/2 * ai_cos_a + ai_car_width/3 * ai_sin_a, 
                                ai_y + ai_car_length/2 * ai_sin_a - ai_car_width/3 * ai_cos_a)
            pygame.draw.circle(self.screen, (255, 255, 200), ai_headlight_left, 2)
            pygame.draw.circle(self.screen, (255, 255, 200), ai_headlight_right, 2)
            
            # AI car wheels (smaller)
            ai_wheel_radius = 3
            ai_front_wheel_left = (ai_x + ai_car_length/3 * ai_cos_a - ai_car_width/2 * ai_sin_a, 
                                 ai_y + ai_car_length/3 * ai_sin_a + ai_car_width/2 * ai_cos_a)
            ai_front_wheel_right = (ai_x + ai_car_length/3 * ai_cos_a + ai_car_width/2 * ai_sin_a, 
                                  ai_y + ai_car_length/3 * ai_sin_a - ai_car_width/2 * ai_cos_a)
            ai_back_wheel_left = (ai_x - ai_car_length/3 * ai_cos_a - ai_car_width/2 * ai_sin_a, 
                                ai_y - ai_car_length/3 * ai_sin_a + ai_car_width/2 * ai_cos_a)
            ai_back_wheel_right = (ai_x - ai_car_length/3 * ai_cos_a + ai_car_width/2 * ai_sin_a, 
                                 ai_y - ai_car_length/3 * ai_sin_a - ai_car_width/2 * ai_cos_a)
            
            pygame.draw.circle(self.screen, (20, 20, 20), ai_front_wheel_left, ai_wheel_radius)
            pygame.draw.circle(self.screen, (20, 20, 20), ai_front_wheel_right, ai_wheel_radius)
            pygame.draw.circle(self.screen, (20, 20, 20), ai_back_wheel_left, ai_wheel_radius)
            pygame.draw.circle(self.screen, (20, 20, 20), ai_back_wheel_right, ai_wheel_radius)
        
        # Enhanced UI with better styling
        # Background panel for UI
        ui_panel = pygame.Surface((300, 180), pygame.SRCALPHA)
        ui_panel.fill((0, 0, 0, 150))
        self.screen.blit(ui_panel, (10, 10))
        
        # Speed display with better formatting
        speed_text = self.font.render(f"SPEED: {speed:.1f}", True, (255, 255, 255))
        self.screen.blit(speed_text, (20, 20))
        
        # Lap counter (big and prominent)
        lap_text = self.font.render(f"LAP: {self.lap_count}", True, (255, 255, 0))
        self.screen.blit(lap_text, (20, 50))
        
        # Current lap time
        current_lap_text = self.small_font.render(f"Current: {self.total_time:.2f}s", True, (200, 200, 200))
        self.screen.blit(current_lap_text, (20, 85))
        
        # Best lap time
        if self.best_lap_time != float('inf'):
            best_lap_text = self.small_font.render(f"Best: {self.best_lap_time:.2f}s", True, (0, 255, 0))
            self.screen.blit(best_lap_text, (20, 110))
        
        # Distance from center
        dist_from_center = np.linalg.norm(self.center - np.array([x, y]))
        dist_text = self.small_font.render(f"Distance: {dist_from_center:.1f}", True, (200, 200, 200))
        self.screen.blit(dist_text, (20, 135))
        
        # Steps counter
        steps_text = self.small_font.render(f"Steps: {self.steps}", True, (200, 200, 200))
        self.screen.blit(steps_text, (20, 160))
        
        # Leaderboard panel
        leaderboard_panel = pygame.Surface((200, 120), pygame.SRCALPHA)
        leaderboard_panel.fill((0, 0, 0, 150))
        self.screen.blit(leaderboard_panel, (self.width - 210, 10))
        
        # Leaderboard title
        leaderboard_title = self.small_font.render("LEADERBOARD", True, (255, 255, 255))
        self.screen.blit(leaderboard_title, (self.width - 200, 20))
        
        # Player position
        player_text = self.small_font.render(f"1. YOU (Red) - L{self.lap_count}", True, (255, 50, 50))
        self.screen.blit(player_text, (self.width - 200, 45))
        
        # AI car positions
        y_offset = 70
        for i, car in enumerate(self.ai_cars):
            position = i + 2
            car_text = self.small_font.render(f"{position}. {car['name']} - L{car['lap_count']}", True, car["color"])
            self.screen.blit(car_text, (self.width - 200, y_offset))
            y_offset += 25
        
        # Track center indicator (small green dot)
        pygame.draw.circle(self.screen, (50, 255, 50), self.center, 3)
        
        pygame.display.flip()
        self.clock.tick(60)

    def close(self):
        if self.render_mode:
            pygame.quit()


# Simple test
if __name__ == "__main__":
    env = RacingEnv(render_mode=True)
    obs, _ = env.reset()
    done = False
    while not done:
        action = np.random.randint(0, 5)
        obs, reward, done, _, _ = env.step(action)
    env.close()
