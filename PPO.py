import tensorflow as tf
import numpy as np
import pandas as pd
import gym
from gym import spaces
import datetime

# =====================
# Load dataset
# =====================
orders = pd.read_csv(r"D:\Tài liệu học\orders1.csv").dropna(subset=['weight']).reset_index(drop=True)
drivers = pd.read_csv(r"D:\Tài liệu học\drivers.csv")
travel_time = pd.read_csv(r"D:\Tài liệu học\travel_time.csv", index_col=0)

# Parse latest_time to minutes since 00:00 of the day
orders['parsed_deadline'] = pd.to_datetime(orders['latest_time'], format='%m/%d/%Y %H:%M').apply(
    lambda x: x.hour * 60 + x.minute
)


# =====================
# Environment
# =====================
class DeliveryEnv(gym.Env):
    metadata = {'render_modes': []}

    def __init__(self, orders, drivers, travel_time):
        super(DeliveryEnv, self).__init__()
        self.orders = orders
        self.drivers = drivers
        self.travel_time = travel_time

        self.num_orders = len(self.orders)
        self.num_drivers = len(self.drivers)

        self.action_space = spaces.Discrete(self.num_orders * self.num_drivers)
        # Observation: load + time for each driver + mask for unassigned orders
        self.observation_space = spaces.Box(
            low=0, high=1,
            shape=(self.num_drivers * 2 + self.num_orders,),
            dtype=np.float32
        )
        self.reset()

    def reset(self):
        self.unassigned_orders = set(range(self.num_orders))
        self.driver_state = {
            d: {
                "load": 0,
                "time": 0,
                "loc": self.drivers.loc[d, "current_place"],
                "capacity": self.drivers.loc[d, "maximum_load"]
            }
            for d in range(self.num_drivers)
        }
        self.assignments = []  # (order, driver, finish_time)
        return self._get_obs()

    def step(self, action):
        driver_id = action // self.num_orders
        order_id = action % self.num_orders

        reward, done = 0, False

        # Check if order is already assigned
        if order_id not in self.unassigned_orders:
            return self._get_obs(), -10, False, {}

        order = self.orders.loc[order_id]
        driver = self.driver_state[driver_id]

        # Check load capacity
        if driver["load"] + order["weight"] > driver["capacity"]:
            return self._get_obs(), -20, False, {}

        # Travel time (from driver's current loc to order's destination)
        travel = self.travel_time.loc[driver["loc"], order["destination_cell"]]
        delivery_time = driver["time"] + travel

        # Check deadline
        if delivery_time > order["parsed_deadline"]:
            return self._get_obs(), -30, False, {}

        # Update state
        driver["load"] += order["weight"]
        driver["time"] = delivery_time
        driver["loc"] = order["destination_cell"]
        self.unassigned_orders.remove(order_id)
        self.assignments.append((order_id, driver_id, delivery_time))

        # Default reward is 0, final reward based on makespan
        if len(self.unassigned_orders) == 0:
            max_time = max(d["time"] for d in self.driver_state.values())
            reward = -max_time
            done = True

        return self._get_obs(), reward, done, {}

    def _get_obs(self):
        obs = []
        for d in self.driver_state.values():
            obs.append(d["load"] / (d["capacity"] + 1e-6))  # Normalize load
            obs.append(d["time"] / (24 * 60))  # Normalize time (1 day = 1440 min)
        obs += [1 if o in self.unassigned_orders else 0 for o in range(self.num_orders)]
        return np.array(obs, dtype=np.float32)


# =====================
# Actor-Critic model
# =====================
class ActorCritic(tf.keras.Model):
    def __init__(self, state_size, action_size):
        super(ActorCritic, self).__init__()
        self.dense1 = tf.keras.layers.Dense(128, activation='relu')
        self.policy_logits = tf.keras.layers.Dense(action_size)
        self.value = tf.keras.layers.Dense(1)

    def call(self, state, mask=None):
        x = self.dense1(state)
        logits = self.policy_logits(x)
        if mask is not None:
            logits = logits + (mask * -1e9)  # Mask invalid actions
        return logits, self.value(x)


# =====================
# PPO Loss
# =====================
def ppo_loss(old_logits, old_values, advantages, states, actions, returns,
             action_size, clip_ratio, epochs, model, optimizer):
    def compute_loss(logits, values, actions, returns):
        actions_onehot = tf.one_hot(actions, action_size, dtype=tf.float32)
        policy = tf.nn.softmax(logits)
        action_probs = tf.reduce_sum(actions_onehot * policy, axis=1)
        old_policy = tf.nn.softmax(old_logits)
        old_action_probs = tf.reduce_sum(actions_onehot * old_policy, axis=1)

        ratio = tf.exp(tf.math.log(action_probs + 1e-10) -
                       tf.math.log(old_action_probs + 1e-10))
        clipped_ratio = tf.clip_by_value(ratio, 1 - clip_ratio, 1 + clip_ratio)
        policy_loss = -tf.reduce_mean(
            tf.minimum(ratio * advantages, clipped_ratio * advantages))

        value_loss = tf.reduce_mean(tf.square(values - returns))
        entropy_bonus = tf.reduce_mean(policy * tf.math.log(policy + 1e-10))

        return policy_loss + 0.5 * value_loss - 0.01 * entropy_bonus

    for _ in range(epochs):
        with tf.GradientTape() as tape:
            logits, values = model(states)
            loss = compute_loss(logits, values, actions, returns)
        gradients = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(gradients, model.trainable_variables))
    return loss


# =====================
# Training PPO
# =====================
env = DeliveryEnv(orders, drivers, travel_time)
state_size = env.observation_space.shape[0]
action_size = env.action_space.n

gamma = 0.99
lr_actor = 0.001
clip_ratio = 0.2
epochs = 5
max_episodes = 200
max_steps = 200

model = ActorCritic(state_size, action_size)
optimizer = tf.keras.optimizers.Adam(lr_actor)

best_reward = float('-inf')
best_assignments = []

for episode in range(max_episodes):
    states, actions, rewards, values, returns = [], [], [], [], []
    state = env.reset()


    # Create mask for invalid actions
    def get_action_mask():
        mask = np.ones(action_size, dtype=np.float32)
        for a in range(action_size):
            d = a // env.num_orders
            o = a % env.num_orders
            if o not in env.unassigned_orders or \
                    env.driver_state[d]["load"] + env.orders.loc[o, "weight"] > env.driver_state[d]["capacity"]:
                mask[a] = 0
        return mask


    for step in range(max_steps):
        state_tensor = tf.expand_dims(tf.convert_to_tensor(state), 0)
        mask = get_action_mask()
        logits, value = model(state_tensor, mask=tf.convert_to_tensor(mask, dtype=tf.float32))

        action = tf.random.categorical(logits, 1)[0, 0].numpy()
        next_state, reward, done, _ = env.step(action)

        states.append(state_tensor)
        actions.append(action)
        rewards.append(reward)
        values.append(value)

        state = next_state
        if done:
            discounted_sum = 0
            returns_batch = []
            for r in rewards[::-1]:
                discounted_sum = r + gamma * discounted_sum
                returns_batch.append(discounted_sum)
            returns_batch.reverse()

            states = tf.concat(states, axis=0)
            actions = np.array(actions, dtype=np.int32)
            values = tf.concat(values, axis=0)
            returns_batch = tf.convert_to_tensor(returns_batch, dtype=tf.float32)
            old_logits, _ = model(states)

            loss = ppo_loss(old_logits, values,
                            returns_batch - tf.squeeze(values),
                            states, actions, returns_batch,
                            action_size, clip_ratio, epochs, model, optimizer)
            print(f"Episode {episode + 1}, Loss {loss.numpy():.4f}, Reward {np.sum(rewards):.2f}")

            # Track best assignments
            if np.sum(rewards) > best_reward:
                best_reward = np.sum(rewards)
                best_assignments = env.assignments.copy()
            break

# =====================
# Print assignments after training
# =====================
print("\nBest Assignments:")
for order_id, driver_id, finish_time in best_assignments:
    print(f"Order {order_id} -> Driver {driver_id}, Delivered at {finish_time:.2f} minutes")
max_time = max([t for _, _, t in best_assignments]) if best_assignments else 0
print(f"Total delivery makespan (latest delivery): {max_time:.2f} minutes")