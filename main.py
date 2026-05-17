import gymnasium as gym
from tqdm import tqdm

from LinearAgent import LinearAgent
from TileCoding import TileCoding

# Create our training environment - a cart with a pole that needs balancing
n_episodes = 500
env = gym.make("CartPole-v1")
test_env = gym.make("CartPole-v1", render_mode="human")
# Reset environment to start a new episode


encoder = TileCoding()
agent = LinearAgent(
    learning_rate=0.1 / encoder.num_tilings,
    initial_epsilon = 1.0,
    epsilon_decay = 0.99,
    final_epsilon = 0.01,
    discount_factor = 0.99,
    feature_dim=encoder.num_features,
    action_dim = 2,
    encoder = encoder
)



for episode in tqdm(range(n_episodes)):
    episode_over = False
    total_reward = 0
    observation, info = env.reset()
    while not episode_over:
        action = agent.get_action(observation)

        # Take the action and see what happens
        next_observation, reward, terminated, truncated, info = env.step(action)
        agent.update(observation,action,reward,next_observation,terminated or truncated)

        # reward: +1 for each step the pole stays upright
        # terminated: True if pole falls too far (agent failed)
        # truncated: True if we hit the time limit (500 steps)
        observation = next_observation
        total_reward += reward
        episode_over = terminated or truncated
    agent.decay_epsilon()

agent.epsilon = 0

for episode in range(5):  # Watch 5 episodes
    obs, _ = test_env.reset()
    done = False
    total_reward = 0
    while not done:
        action = agent.get_action(obs)  # epsilon=0 for pure exploitation
        obs, reward, terminated, truncated, _ = test_env.step(action)
        done = terminated or truncated
        total_reward += reward

    print(total_reward)