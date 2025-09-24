import numpy as np
import pandas as pd
import random
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from datetime import datetime
from collections import deque

# ================== Load dữ liệu ==================
orders = pd.read_csv(r"C:\Users\lenovo\Documents\NCKH\dataset\orders1.csv")
drivers = pd.read_csv(r"C:\Users\lenovo\Documents\NCKH\dataset\drivers.csv")
travel_time = pd.read_csv(r"D:\Tài liệu học\travel_time.csv")

# Làm sạch dữ liệu
required_columns = ['order_id', 'origin_cell', 'destination_cell', 'latest_time', 'weight']
if not all(col in orders.columns for col in required_columns):
    raise ValueError("Dữ liệu orders thiếu một hoặc nhiều cột cần thiết: " + str(required_columns))

orders = orders.dropna(how='all')
orders['latest_time'] = pd.to_datetime(orders['latest_time'], format='%m/%d/%Y %H:%M', errors='coerce')
orders = orders.dropna(subset=['latest_time'])

if orders.empty:
    raise ValueError("Dữ liệu orders rỗng sau khi làm sạch.")


# ================== Môi trường Dispatch ==================
class DispatchEnv:
    def __init__(self, orders, drivers, travel_time):
        self.orders = orders.copy()
        self.drivers = drivers.copy()
        self.travel_time = travel_time
        self.gamma_z = 5
        self.start_time = datetime(2025, 8, 1, 8, 0)
        self.hex_cells = set(travel_time['HEX_ID'].values)
        self.max_possible_makespan = 500  # Ước lượng, điều chỉnh nếu cần
        self.reset()

    def reset(self):
        self.unassigned_orders = set(self.orders["order_id"].values)
        self.driver_status = {
            d: {
                'orders': [],
                'current_load': 0,
                'current_time': self.start_time,
                'current_place': self.drivers[self.drivers['driver_id'] == d]['current_place'].iloc[0]
            } for d in self.drivers["driver_id"]
        }
        self.total_time = 0
        self.assignments = []
        self.tried_actions = set()  # Theo dõi các hành động đã thử trong bước
        return self._get_state()

    def _get_state(self):
        total_load = sum([status['current_load'] for status in self.driver_status.values()])
        num_unassigned = len(self.unassigned_orders)
        avg_travel_time = 0
        driver_orders = [len(status['orders']) for status in self.driver_status.values()]
        avg_latest_time = 0
        dest_counts = np.zeros(len(self.hex_cells))
        hex_to_idx = {hex_id: idx for idx, hex_id in enumerate(self.hex_cells)}
        current_makespan = max([(status['current_time'] - self.start_time).total_seconds() / 60
                                for status in self.driver_status.values()], default=0)
        if self.unassigned_orders:
            latest_times = [(self.orders[self.orders['order_id'] == oid]['latest_time'].iloc[
                                 0] - self.start_time).total_seconds() / 60
                            for oid in self.unassigned_orders]
            avg_latest_time = np.mean(latest_times) if latest_times else 0
            for oid in self.unassigned_orders:
                dest = self.orders[self.orders['order_id'] == oid]['destination_cell'].iloc[0]
                if dest in hex_to_idx:
                    dest_counts[hex_to_idx[dest]] += 1
            travel_times = []
            for status in self.driver_status.values():
                row = self.travel_time.loc[
                    self.travel_time['HEX_ID'] == status['current_place'], self.travel_time.columns[1:]].values
                if len(row) > 0:
                    mean_time = np.nanmean(row)
                    if not np.isnan(mean_time):
                        travel_times.append(mean_time)
            avg_travel_time = np.mean(travel_times) if travel_times else 0
        return np.concatenate(([num_unassigned, total_load, avg_travel_time, current_makespan] +
                               driver_orders + [avg_latest_time], dest_counts), dtype=np.float32)

    def step(self, action):
        if not self.unassigned_orders:
            return self._get_state(), 0, True, {}

        orders_list = list(self.unassigned_orders)
        drivers_list = list(self.driver_status.keys())

        if not orders_list or not drivers_list:
            return self._get_state(), -1, True, {}

        order_idx = action % len(orders_list)
        driver_idx = (action // len(orders_list)) % len(drivers_list)
        order_id = orders_list[order_idx]
        driver_id = drivers_list[driver_idx]

        # Kiểm tra hành động đã thử chưa
        action_key = (order_id, driver_id)
        if action_key in self.tried_actions:
            return self._get_state(), -1, False, {}  # Phạt nhẹ và tiếp tục thử

        self.tried_actions.add(action_key)

        order = self.orders[self.orders["order_id"] == order_id].iloc[0]
        driver = self.drivers[self.drivers["driver_id"] == driver_id].iloc[0]

        from_hex = self.driver_status[driver_id]["current_place"]
        to_hex = order["origin_cell"]
        t_ij_row = self.travel_time.loc[self.travel_time['HEX_ID'] == from_hex, to_hex]
        t_ij = t_ij_row.values[0] if len(t_ij_row) > 0 and not np.isnan(t_ij_row.values).any() else float('inf')

        current_time = self.driver_status[driver_id]['current_time']
        arrival_time = current_time + pd.Timedelta(minutes=t_ij)
        arrival_time = arrival_time.replace(minute=min(arrival_time.minute, 59), second=0, microsecond=0)

        delivery_hex = order["destination_cell"]
        t_jk_row = self.travel_time.loc[self.travel_time['HEX_ID'] == to_hex, delivery_hex]
        t_jk = t_jk_row.values[0] if len(t_jk_row) > 0 and not np.isnan(t_jk_row.values).any() else float('inf')
        delivery_time = arrival_time + pd.Timedelta(minutes=t_jk)

        reward = 0
        done = False

        # Kiểm tra ràng buộc
        if (pd.isna(delivery_time) or pd.isna(order["latest_time"]) or t_ij == float('inf') or t_jk == float('inf') or
                delivery_time > order["latest_time"] or
                self.driver_status[driver_id]['current_load'] + order["weight"] > driver["maximum_load"] or
                sum(1 for status in self.driver_status.values() if
                    status['current_place'] == order["destination_cell"]) +
                (1 if self.driver_status[driver_id]['current_place'] != order[
                    "destination_cell"] else 0) > self.gamma_z):

            # Nếu tất cả hành động cho đơn hiện tại đã thử, chuyển sang đơn khác
            if len(self.tried_actions) >= len(orders_list) * len(drivers_list):
                self.tried_actions.clear()
                return self._get_state(), -1, False, {}  # Phạt nhẹ, không kết thúc episode

            return self._get_state(), -1, False, {}  # Phạt nhẹ và tiếp tục thử

        # Gán đơn hàng
        self.tried_actions.clear()  # Reset hành động đã thử khi gán thành công
        self.driver_status[driver_id]['orders'].append(order_id)
        self.driver_status[driver_id]['current_load'] += order["weight"]
        self.driver_status[driver_id]['current_time'] = delivery_time
        self.driver_status[driver_id]['current_place'] = order["destination_cell"]
        self.drivers.loc[self.drivers["driver_id"] == driver_id, "current_place"] = order["destination_cell"]
        self.unassigned_orders.remove(order_id)
        self.assignments.append({
            'order_id': order_id,
            'driver_id': driver_id,
            'delivery_time': delivery_time
        })

        time_since_start = (delivery_time - self.start_time).total_seconds() / 60
        current_makespan = max([(status['current_time'] - self.start_time).total_seconds() / 60
                                for status in self.driver_status.values()])
        reward += 0.5  # Thưởng gán hợp lệ
        reward -= time_since_start / self.max_possible_makespan
        reward -= current_makespan / self.max_possible_makespan
        if delivery_time <= order["latest_time"]:
            reward += 0.5

        print(f"Assigned: Order {order_id} -> Driver {driver_id}, Delivered at: {delivery_time}")

        if not self.unassigned_orders:
            done = True
            max_delivery_time = max([status['current_time'] for status in self.driver_status.values()])
            makespan = (max_delivery_time - self.start_time).total_seconds() / 60
            reward += 10 / (makespan / self.max_possible_makespan + 0.1)
            print(f"\nEpisode completed! All orders assigned. Makespan: {makespan:.2f} mins")
            print("Final Assignments:")
            for assignment in self.assignments:
                print(f"Order {assignment['order_id']} -> Driver {assignment['driver_id']}, "
                      f"Delivered at: {assignment['delivery_time']}")

        return self._get_state(), reward, done, {}


# ================== Mạng Double DQN ==================
class DQN(nn.Module):
    def __init__(self, state_size, action_size):
        super(DQN, self).__init__()
        self.fc1 = nn.Linear(state_size, 64)  # Giảm units để chạy nhanh hơn
        self.fc2 = nn.Linear(64, 64)
        self.fc3 = nn.Linear(64, 64)
        self.fc4 = nn.Linear(64, action_size)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        return self.fc4(x)


# ================== Training ==================
def train_dqn():
    env = DispatchEnv(orders, drivers, travel_time)
    state_size = len(env.reset())
    action_size = len(orders) * len(drivers)

    policy_net = DQN(state_size, action_size)
    target_net = DQN(state_size, action_size)
    target_net.load_state_dict(policy_net.state_dict())

    optimizer = optim.Adam(policy_net.parameters(), lr=0.002)  # Tăng learning rate
    memory = deque(maxlen=1000)  # Giảm memory để tiết kiệm RAM
    gamma = 0.95
    epsilon = 1.0
    batch_size = 128

    best_episode = -1
    best_reward = float('-inf')
    best_assignments = None
    best_unassigned = None
    best_makespan = float('inf')

    for episode in range(100):  # Giảm xuống 300 episode
        state = env.reset()
        total_reward = 0
        for t in range(500):
            if random.random() < epsilon:
                action = random.randrange(action_size)
            else:
                with torch.no_grad():
                    action = policy_net(torch.FloatTensor(state)).argmax().item()

            next_state, reward, done, _ = env.step(action)
            memory.append((state, action, reward, next_state, done))

            state = next_state
            total_reward += reward

            if len(memory) >= batch_size:
                batch = random.sample(memory, batch_size)
                states, actions, rewards, next_states, dones = zip(*batch)
                states = torch.FloatTensor(states)
                actions = torch.LongTensor(actions)
                rewards = torch.FloatTensor(rewards)
                next_states = torch.FloatTensor(next_states)
                dones = torch.FloatTensor(dones)

                current_q_values = policy_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)
                next_actions = policy_net(next_states).argmax(dim=1)
                next_q_values = target_net(next_states).gather(1, next_actions.unsqueeze(1)).squeeze(1)
                target_q_values = rewards + (1 - dones) * gamma * next_q_values

                loss = F.mse_loss(current_q_values, target_q_values)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            if done:
                break

        max_delivery_time = max([status['current_time'] for status in env.driver_status.values()],
                                default=env.start_time)
        makespan = (max_delivery_time - env.start_time).total_seconds() / 60

        epsilon = max(0.01, epsilon * 0.99)
        if episode % 2 == 0:
            target_net.load_state_dict(policy_net.state_dict())
        print(f"Episode {episode}, Total reward {total_reward:.2f}, Makespan: {makespan:.2f} mins")

        if makespan < best_makespan:
            best_reward = total_reward
            best_episode = episode
            best_assignments = env.assignments.copy()
            best_unassigned = list(env.unassigned_orders)
            best_makespan = makespan

    # In kết quả tốt nhất
    if best_assignments:
        print("\nKết quả tốt nhất (Episode {} với phần thưởng {}, Makespan: {:.2f} mins):".format(best_episode,
                                                                                                  best_reward,
                                                                                                  best_makespan))
        for assignment in best_assignments:
            print(f"Order {assignment['order_id']} -> Driver {assignment['driver_id']}, "
                  f"Delivered at: {assignment['delivery_time']}")
        if best_unassigned:
            print(f"Đơn chưa gán: {', '.join(best_unassigned)}")
        else:
            print("Gán hết toàn bộ đơn hàng.")
    else:
        print("\nKhông có episode nào gán được đơn hàng.")


if __name__ == "__main__":
    train_dqn()