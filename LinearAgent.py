import gymnasium
import numpy as np
from numpy.typing import NDArray

from Encoder import Encoder


class LinearAgent:
    def __init__(
            self,
            learning_rate:float,
            initial_epsilon:float,
            epsilon_decay:float,
            final_epsilon:float,
            discount_factor:float,
            feature_dim:int,
            action_dim:int,
            encoder:Encoder
    ):
        self.learning_rate =learning_rate
        self.epsilon = initial_epsilon
        self.epsilon_decay = epsilon_decay
        self.final_epsilon = final_epsilon
        self.discount_factor = discount_factor
        self.encoder = encoder
        self.action_dim = action_dim
        # it is assumed that actions are to be returned as a 0 indexed array that is the
        # 0 corresponds to first action, 1 corresponds to second action and so on

        # Each row corresponds to the action weights of a single action
        self.weights = np.zeros((action_dim,feature_dim),dtype=np.float64)


    def get_q_values(self,state:NDArray[np.float64]):
        features = self.encoder.encode(state)
        return self.weights @ features

    def get_action(self,state):
        if np.random.random() < self.epsilon:
            return np.random.randint(0, self.action_dim)
        else:
            return np.argmax(self.get_q_values(state))

    def update(self,state:NDArray[np.float64],action:int,reward,next_state:NDArray[np.float64],done:bool):
        # State is the raw state from the env and the features are the encoded vector
        curr_features = self.encoder.encode(state)

        target = reward if done else (reward + self.discount_factor * np.max(self.get_q_values(next_state)))
        err = target - (self.weights[action] @ curr_features)
        self.weights[action] += self.learning_rate * err * curr_features

    def decay_epsilon(self):
        if self.epsilon > self.final_epsilon:
            self.epsilon = self.epsilon * self.epsilon_decay




