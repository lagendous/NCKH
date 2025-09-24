import pandas as pd
import numpy as np
import random
from collections import deque
import asyncio
from datetime import datetime, timedelta
import os
from itertools import permutations

# Hyperparameters
EPSILON_START = 1.0
EPSILON_END = 0.4
EPSILON_DECAY = 0.9999
LEARNING_RATE = 0.001
GAMMA = 0.99
N_STEPS = 100
N_ROLLOUTS = 100
N_ITERATIONS = 100
BATCH_SIZE = 32
N_EPOCHS = 5
TARGET_UPDATE_FREQ = 100
REPLAY_MEMORY_SIZE = 10000
TAU = 0.1
STATE_CLIP = 1e6
MAX_TIME_DIFF = 1000
MAX_REWARD = 1000

# Đường dẫn đến file dữ liệu
DATA_PATH = r"C:\Users\lenovo\Documents\NCKH\dataset"

# Đọc dữ liệu từ file CSV
def load_data():
    try:
        for file in ['drivers.csv', 'orders.csv', 'travel_time.csv']:
            file_path = os.path.join(DATA_PATH, file)
            if not os.path.exists(file_path):
                raise FileNotFoundError(f"File not found: {file_path}")

        drivers_df = pd.read_csv(os.path.join(DATA_PATH, 'drivers.csv'))
        orders_df = pd.read_csv(os.path.join(DATA_PATH, 'orders.csv'))
        travel_time_df = pd.read_csv(os.path.join(DATA_PATH, 'travel_time.csv'), index_col=0)

        drivers_df['timestamp'] = pd.to_datetime(
            drivers_df['timestamp'], format='%m/%d/%Y %H:%M', errors='coerce'
        )
        drivers_df = drivers_df.dropna(subset=['timestamp', 'current_place'])

        orders_df['latest_time'] = orders_df['latest_time'].str.strip()
        orders_df['latest_time'] = pd.to_datetime(
            orders_df['latest_time'], format='%m/%d/%Y %H:%M', errors='coerce'
        )
        orders_df = orders_df.dropna(subset=['latest_time'])
        if len(orders_df) == 0:
            raise ValueError("Không có đơn hàng hợp lệ trong orders.csv")

        drivers = {row['driver_id']: {
            'maximum_load': row['maximum_load'],
            'timestamp': row['timestamp'],
            'current_place': row['current_place']
        } for _, row in drivers_df.iterrows()}
        if len(drivers) == 0:
            raise ValueError("Không có tài xế hợp lệ trong drivers.csv")

        orders = orders_df.to_dict('records')

        hex_ids = travel_time_df.index.tolist()
        travel_time = travel_time_df.to_numpy()
        if np.any(np.isnan(travel_time)) or np.any(np.isinf(travel_time)):
            raise ValueError("travel_time.csv chứa giá trị NaN hoặc vô cực")

        for order in orders:
            if order['origin_cell'] not in hex_ids or order['destination_cell'] not in hex_ids:
                raise ValueError(
                    f"HEX_ID không hợp lệ trong orders.csv: order_id={order['order_id']}, origin={order['origin_cell']}, dest={order['destination_cell']}")
        for driver_id, driver in drivers.items():
            if driver['current_place'] not in hex_ids:
                raise ValueError(
                    f"HEX_ID không hợp lệ trong drivers.csv: driver_id={driver_id}, current_place={driver['current_place']}")

        order_ids = [o['order_id'] for o in orders]
        driver_ids = list(drivers.keys())
        travel_matrix = pd.DataFrame(index=driver_ids, columns=order_ids)
        for d in driver_ids:
            from_cell = drivers[d]['current_place']
            for o in order_ids:
                to_cell = next(order['origin_cell'] for order in orders if order['order_id'] == o)
                travel_matrix.loc[d, o] = travel_time_df.loc[from_cell, to_cell]
        travel_matrix = travel_matrix.to_numpy().astype(float)

        print(f"Đã tải {len(drivers)} tài xế, {len(orders)} đơn hàng")
        return drivers, orders, travel_time_df, hex_ids, travel_matrix
    except Exception as e:
        print(f"Lỗi tải dữ liệu: {e}")
        raise

# Chuyển đổi HEX_ID thành chỉ số
def hex_to_index(hex_id, hex_ids):
    try:
        num = int(hex_id.replace('H', ''))
        idx = num + 1
        idx_0based = idx - 1
        if idx_0based < 0 or idx_0based >= len(hex_ids):
            raise ValueError(f"Chỉ số ngoài phạm vi cho {hex_id}: idx={idx} (0-based: {idx_0based})")
        return idx_0based
    except Exception as e:
        print(f"Lỗi chuyển đổi HEX_ID: {hex_id}, Error: {e}")
        return -1

# Mô hình Q-Network
class QNetwork:
    def __init__(self, input_dim, output_dim):
        self.weights = np.random.randn(input_dim, output_dim) * 0.01
        self.bias = np.zeros(output_dim)

    def forward(self, state):
        if np.any(np.isnan(state)) or np.any(np.isinf(state)):
            print(f"Cảnh báo: Giá trị trạng thái không hợp lệ: {state}")
            return np.zeros_like(self.bias)
        return np.clip(np.dot(state, self.weights) + self.bias, -1e6, 1e6)

    def update(self, state, action, target, learning_rate):
        q_values = self.forward(state)
        error = target - q_values[action]
        if np.isnan(error) or np.isinf(error):
            print(f"Cảnh báo: Giá trị lỗi không hợp lệ: {error}, target: {target}, q_values[{action}]: {q_values[action]}")
            return
        state_clipped = np.clip(state, -STATE_CLIP, STATE_CLIP)
        self.weights += learning_rate * error * state_clipped[:, np.newaxis]
        self.bias[action] += learning_rate * error

# Bộ nhớ phát lại
class ReplayMemory:
    def __init__(self, capacity):
        self.memory = deque(maxlen=capacity)

    def push(self, transition):
        self.memory.append(transition)

    def sample(self, batch_size):
        return random.sample(self.memory, batch_size)

    def __len__(self):
        return len(self.memory)

# Lấy trạng thái
def get_state(driver_loads, pending_orders, driver_timestamps, hex_ids):
    state = []
    for driver_id in drivers:
        load = drivers[driver_id]['maximum_load'] - driver_loads.get(driver_id, 0)
        time_since_start = (datetime.now() - driver_timestamps.get(driver_id, datetime.now())).total_seconds() / 60
        current_place_idx = hex_to_index(drivers[driver_id]['current_place'], hex_ids)
        state.append(np.clip(load, -STATE_CLIP, STATE_CLIP) if not np.isnan(load) else 0.0)
        state.append(np.clip(time_since_start, -MAX_TIME_DIFF, MAX_TIME_DIFF) if not np.isnan(time_since_start) else 0.0)
        state.append(current_place_idx if current_place_idx >= 0 else 0.0)
    actual_orders = len(orders)
    for order in pending_orders:
        time_diff = (order['latest_time'] - datetime.now()).total_seconds() / 60
        if np.isnan(time_diff) or np.isinf(time_diff):
            print(f"Cảnh báo: time_diff không hợp lệ cho đơn hàng {order['order_id']}: {time_diff}")
            time_diff = 0.0
        time_diff = np.clip(time_diff, -MAX_TIME_DIFF, MAX_TIME_DIFF)
        state.extend([
            hex_to_index(order['origin_cell'], hex_ids),
            hex_to_index(order['destination_cell'], hex_ids),
            np.clip(order['weight'], 0, STATE_CLIP),
            time_diff
        ])
    current_state_len = len(state)
    target_state_len = len(drivers) * 3 + actual_orders * 4
    if current_state_len < target_state_len:
        state.extend([0.0] * (target_state_len - current_state_len))
    state = np.array(state, dtype=np.float32)
    if np.any(np.isnan(state)) or np.any(np.isinf(state)):
        print(f"Cảnh báo: Giá trị trạng thái không hợp lệ: {state}")
        state = np.where(np.isnan(state) | np.isinf(state), 0.0, state)
    return state

# Tối ưu hóa thứ tự giao hàng
def optimize_delivery_order(orders, travel_time_df, start_location):
    if not orders:
        return [], [], [], 0
    if len(orders) == 1:
        order = orders[0]
        travel_to_origin = travel_time_df.loc[start_location, order['origin_cell']]
        travel_to_dest = travel_time_df.loc[order['origin_cell'], order['destination_cell']]
        if np.isnan(travel_to_origin) or np.isinf(travel_to_origin) or np.isnan(travel_to_dest) or np.isinf(travel_to_dest):
            print(f"Gỡ lỗi: Thời gian di chuyển không hợp lệ cho đơn hàng {order['order_id']}")
            return [], [], [], float('inf')
        return [order], [order], [travel_to_origin, travel_to_dest], travel_to_origin + travel_to_dest

    best_total_time = float('inf')
    best_pickup_orders = []
    best_delivery_orders = []
    best_segment_times = []
    for pickup_perm in permutations(orders):
        pickup_segment_times = []
        current_location = start_location
        valid = True
        total_pickup_time = 0.0
        for order in pickup_perm:
            travel_to_origin = travel_time_df.loc[current_location, order['origin_cell']]
            if np.isnan(travel_to_origin) or np.isinf(travel_to_origin):
                print(f"Gỡ lỗi: Thời gian di chuyển không hợp lệ đến {order['origin_cell']}: {travel_to_origin}")
                valid = False
                break
            total_pickup_time += travel_to_origin
            pickup_segment_times.append(travel_to_origin)
            current_location = order['origin_cell']
        if not valid:
            continue

        # Bây giờ tối ưu hóa thứ tự giao hàng từ vị trí cuối cùng của giai đoạn lấy hàng
        best_delivery_time = float('inf')
        best_delivery_segment_times = []
        best_delivery_order = []
        for delivery_perm in permutations(orders):
            delivery_segment_times = []
            del_location = current_location
            valid_del = True
            total_delivery_time = 0.0
            for order in delivery_perm:
                travel_to_dest = travel_time_df.loc[del_location, order['destination_cell']]
                if np.isnan(travel_to_dest) or np.isinf(travel_to_dest):
                    print(f"Gỡ lỗi: Thời gian di chuyển không hợp lệ đến {order['destination_cell']}: {travel_to_dest}")
                    valid_del = False
                    break
                total_delivery_time += travel_to_dest
                delivery_segment_times.append(travel_to_dest)
                del_location = order['destination_cell']
            if valid_del and total_delivery_time < best_delivery_time:
                best_delivery_time = total_delivery_time
                best_delivery_segment_times = delivery_segment_times
                best_delivery_order = list(delivery_perm)

        if best_delivery_time == float('inf'):
            continue

        total_time = total_pickup_time + best_delivery_time
        if total_time < best_total_time:
            best_total_time = total_time
            best_pickup_orders = list(pickup_perm)
            best_delivery_orders = best_delivery_order
            best_segment_times = pickup_segment_times + best_delivery_segment_times

    if best_total_time == float('inf'):
        return [], [], [], float('inf')
    return best_pickup_orders, best_delivery_orders, best_segment_times, best_total_time

# Kiểm tra tính hợp lệ của điều phối
def is_valid_assignment(assignment, driver_loads, orders, driver_timestamps, hex_ids, travel_time_df, travel_matrix):
    delivered_orders = []
    driver_completion_times = driver_timestamps.copy()
    driver_current_locations = {d: drivers[d]['current_place'] for d in drivers}
    latest_arrival_time = min(driver_timestamps.values())

    print(f"\nGỡ lỗi: Tổng số đơn hàng cần điều phối: {len(orders)}")
    all_assigned_orders = []
    for order_ids in assignment.values():
        all_assigned_orders.extend(order_ids)
    print(f"Gỡ lỗi: Số đơn hàng được điều phối: {len(all_assigned_orders)}")

    for driver_id, order_ids in assignment.items():
        if not order_ids:
            continue
        driver_load = driver_loads.get(driver_id, 0)
        current_driver_time = driver_timestamps[driver_id]
        current_location = drivers[driver_id]['current_place']

        group_orders = [o for o in orders if o['order_id'] in order_ids]
        if not group_orders:
            print(f"Gỡ lỗi: Không tìm thấy đơn hàng cho tài xế {driver_id}")
            continue

        total_weight = sum(o['weight'] for o in group_orders)
        if total_weight > drivers[driver_id]['maximum_load']:
            print(f"Gỡ lỗi: Tài xế {driver_id} quá tải: {total_weight} > {drivers[driver_id]['maximum_load']}")
            return False, [], min(driver_timestamps.values())

        optimized_pickup_orders, optimized_delivery_orders, segment_times, total_travel_time = optimize_delivery_order(group_orders, travel_time_df, current_location)
        if not optimized_pickup_orders:
            print(f"Gỡ lỗi: Không thể tối ưu hóa lộ trình cho tài xế {driver_id}")
            return False, [], min(driver_timestamps.values())

        current_time = current_driver_time
        segment_index = 0
        pickup_times = {}
        # Giai đoạn lấy hàng (pickup all)
        for order in optimized_pickup_orders:
            travel_to_origin = segment_times[segment_index]
            current_time += timedelta(minutes=travel_to_origin)
            pickup_times[order['order_id']] = current_time
            current_location = order['origin_cell']
            print(f"Gỡ lỗi: Tài xế {driver_id} lấy đơn hàng {order['order_id']} tại {current_time.strftime('%H:%M:%S')} (thời gian di chuyển: {travel_to_origin:.2f} phút, đến {order['origin_cell']})")
            segment_index += 1

        # Giai đoạn giao hàng (deliver all)
        for order in optimized_delivery_orders:
            travel_to_delivery = segment_times[segment_index]
            current_time += timedelta(minutes=travel_to_delivery)
            arrival_time = current_time
            # Kiểm tra ràng buộc thời gian giao hàng
            if arrival_time > order['latest_time']:
                print(f"Gỡ lỗi: Đơn hàng {order['order_id']} giao muộn: {arrival_time} > {order['latest_time']}")
                return False, [], min(driver_timestamps.values())
            travel_duration = (arrival_time - pickup_times[order['order_id']]).total_seconds() / 60
            delivered_orders.append({
                'order_id': order['order_id'],
                'driver_id': driver_id,
                'pickup_time': pickup_times[order['order_id']],
                'arrival_time': arrival_time,
                'latest_time': order['latest_time'],
                'driver_load': total_weight,
                'travel_duration': travel_duration,
                'origin_cell': order['origin_cell'],
                'destination_cell': order['destination_cell']
            })
            print(f"Gỡ lỗi: Tài xế {driver_id} hoàn thành đơn hàng {order['order_id']} vào {arrival_time.strftime('%H:%M:%S')} "
                  f"(lấy hàng: {pickup_times[order['order_id']].strftime('%H:%M:%S')}, thời gian di chuyển tổng: {travel_duration:.2f} phút, "
                  f"từ {order['origin_cell']} → {order['destination_cell']})")
            current_location = order['destination_cell']
            segment_index += 1

        driver_current_locations[driver_id] = current_location
        driver_completion_times[driver_id] = current_time
        latest_arrival_time = max(latest_arrival_time, current_time)

    delivered_order_ids = [order['order_id'] for order in delivered_orders]
    if len(delivered_order_ids) != len(set(delivered_order_ids)):
        print(f"Lỗi: Có đơn hàng trùng lặp trong delivered_orders: {delivered_order_ids}")
        return False, [], min(driver_timestamps.values())
    if len(delivered_order_ids) != len(orders):
        print(f"Lỗi: Chỉ giao được {len(delivered_order_ids)}/{len(orders)} đơn hàng")
        return False, [], min(driver_timestamps.values())

    print(f"Thành công: Đã giao {len(delivered_orders)} đơn hàng")
    return True, delivered_orders, latest_arrival_time

# Tính phần thưởng
def calculate_reward(delivered_orders, driver_loads):
    reward = 0
    total_orders = len(delivered_orders)

    used_drivers = len({order['driver_id'] for order in delivered_orders})
    reward += used_drivers * 5

    if driver_loads:
        load_diff = max(driver_loads.values()) - min(driver_loads.values())
        if not np.isnan(load_diff) and not np.isinf(load_diff) and load_diff <= 5:
            reward += 5 * total_orders

    if total_orders == len(orders):
        reward += 50

    return min(reward, MAX_REWARD)

# Đánh giá hiệu suất
def evaluate_performance(delivered_orders, driver_timestamps):
    total_delivery_time = 0
    on_time_deliveries = 0
    late_deliveries = 0
    used_drivers = set()

    for order in delivered_orders:
        used_drivers.add(order['driver_id'])
        if order['arrival_time'] <= order['latest_time']:
            on_time_deliveries += 1
        else:
            late_deliveries += 1
        driver_start_time = driver_timestamps[order['driver_id']]
        total_delivery_time = max(total_delivery_time,
                                  (order['arrival_time'] - driver_start_time).total_seconds() / 60)

    total_deliveries = len(delivered_orders)
    on_time_rate = on_time_deliveries / total_deliveries if total_deliveries > 0 else 0
    driver_utilization = len(used_drivers) / len(drivers) if drivers else 0

    return {
        'total_delivery_time': total_delivery_time,
        'on_time_rate': on_time_rate,
        'late_deliveries': late_deliveries,
        'total_deliveries': total_deliveries,
        'used_drivers': len(used_drivers),
        'driver_utilization': driver_utilization
    }

async def main():
    global drivers, orders, travel_time_df, hex_ids, travel_matrix
    drivers, orders, travel_time_df, hex_ids, travel_matrix = load_data()

    num_drivers = len(drivers)
    num_orders = len(orders)
    input_dim = num_drivers * 3 + num_orders * 4
    output_dim = num_drivers * num_orders
    q_network = QNetwork(input_dim, output_dim)
    target_network = QNetwork(input_dim, output_dim)
    target_network.weights = q_network.weights.copy()
    target_network.bias = q_network.bias.copy()
    replay_memory = ReplayMemory(REPLAY_MEMORY_SIZE)
    epsilon = EPSILON_START
    total_steps = 0

    best_iteration = -1
    best_metrics = None
    best_total_delivery = float('inf')
    best_latest_arrival_time = None
    best_delivered_orders = None
    best_assignment = None

    for k in range(N_ITERATIONS):
        driver_loads = {d: 0 for d in drivers}
        pending_orders = orders.copy()
        driver_timestamps = {d: drivers[d]['timestamp'] for d in drivers}
        assignment = {d: [] for d in drivers}

        state = get_state(driver_loads, pending_orders, driver_timestamps, hex_ids)
        step_count = 0
        max_steps = min(N_ROLLOUTS, len(pending_orders) * num_drivers)

        print(f"\n--- Vòng lặp {k} ---")
        print(f"Bắt đầu với {len(pending_orders)} đơn hàng để điều phối cho {num_drivers} tài xế")

        while step_count < max_steps and pending_orders:
            valid_order_ids = [o['order_id'] for o in pending_orders]
            if not valid_order_ids:
                break

            valid_actions = []
            for d_idx, driver_id in enumerate(drivers.keys()):
                current_load = driver_loads.get(driver_id, 0)
                remaining_capacity = drivers[driver_id]['maximum_load'] - current_load
                for o_idx, order in enumerate(orders):
                    if order['order_id'] in valid_order_ids and order['weight'] <= remaining_capacity:
                        action = d_idx * num_orders + o_idx
                        valid_actions.append((action, driver_id, order['order_id']))

            if not valid_actions:
                print(f"Gỡ lỗi: Không còn hành động hợp lệ tại bước {step_count}")
                break

            if random.random() < epsilon:
                action_info = random.choice(valid_actions)
                action = action_info[0]
            else:
                q_values = q_network.forward(state)
                best_action = -1
                best_q_value = float('-inf')
                for action, _, _ in valid_actions:
                    if q_values[action] > best_q_value:
                        best_q_value = q_values[action]
                        best_action = action
                if best_action != -1:
                    action = best_action
                else:
                    action = random.choice([a for a, _, _ in valid_actions])

            driver_idx = action // num_orders
            order_idx = action % num_orders
            driver_id = list(drivers.keys())[driver_idx]
            order_id = orders[order_idx]['order_id']

            if order_id not in valid_order_ids:
                step_count += 1
                continue

            order = next(o for o in pending_orders if o['order_id'] == order_id)
            current_load = driver_loads.get(driver_id, 0)
            if order['weight'] > drivers[driver_id]['maximum_load'] - current_load:
                step_count += 1
                continue

            assignment[driver_id].append(order_id)
            driver_loads[driver_id] = current_load + order['weight']
            pending_orders = [o for o in pending_orders if o['order_id'] != order_id]

            next_state = get_state(driver_loads, pending_orders, driver_timestamps, hex_ids)
            reward = 0
            done = len(pending_orders) == 0
            replay_memory.push((state, action, reward, next_state, done))
            state = next_state
            total_steps += 1
            step_count += 1

            print(f"Bước {step_count}: Gán đơn hàng {order_id} cho tài xế {driver_id} (còn lại: {len(pending_orders)} đơn hàng)")

        valid, delivered_orders, latest_arrival_time = is_valid_assignment(
            assignment, driver_loads, orders, driver_timestamps, hex_ids, travel_time_df, travel_matrix
        )
        if not valid:
            print(f"Vòng lặp {k}: Phân công không hợp lệ, bỏ qua")
            continue

        reward = calculate_reward(delivered_orders, driver_loads)
        if len(replay_memory) > 0:
            for i in range(len(replay_memory.memory) - step_count, len(replay_memory.memory)):
                if 0 <= i < len(replay_memory.memory):
                    transition = replay_memory.memory[i]
                    replay_memory.memory[i] = (transition[0], transition[1], reward/step_count, transition[3], transition[4])

        total_delivery = (latest_arrival_time - min(driver_timestamps.values())).total_seconds() / 60
        print(f"Vòng lặp {k}: Tổng thời gian giao hàng = {total_delivery:.2f} phút, Reward = {reward:.2f}")

        metrics = evaluate_performance(delivered_orders, driver_timestamps)
        if metrics['total_deliveries'] == len(orders) and metrics['total_delivery_time'] < best_total_delivery:
            best_total_delivery = metrics['total_delivery_time']
            best_metrics = metrics
            best_iteration = k
            best_latest_arrival_time = latest_arrival_time
            best_delivered_orders = delivered_orders.copy()
            best_assignment = assignment.copy()
            print(f"*** Tìm thấy giải pháp tốt hơn tại vòng lặp {k}! ***")

        if len(replay_memory) >= BATCH_SIZE:
            for j in range(N_EPOCHS):
                batch = replay_memory.sample(min(BATCH_SIZE, len(replay_memory)))
                for state, action, r, next_state, done in batch:
                    if done:
                        target = r
                    else:
                        next_q_values = target_network.forward(next_state)
                        if np.any(np.isnan(next_q_values)) or np.any(np.isinf(next_q_values)):
                            print(f"Cảnh báo: Giá trị Q tiếp theo không hợp lệ: {next_q_values}")
                            continue
                        target = r + GAMMA * np.max(next_q_values)
                    if np.isnan(target) or np.isinf(target):
                        print(f"Cảnh báo: Giá trị target không hợp lệ: {target}")
                        continue
                    q_network.update(state, action, target, LEARNING_RATE)

        if total_steps % TARGET_UPDATE_FREQ == 0 and total_steps > 0:
            target_network.weights = TAU * q_network.weights + (1 - TAU) * target_network.weights
            target_network.bias = TAU * q_network.bias + (1 - TAU) * target_network.bias

        epsilon = max(EPSILON_END, epsilon * EPSILON_DECAY)

        if k % 100 == 0 and k > 0:
            print(f"\nTiến trình tại vòng lặp {k}:")
            print(f"Thời gian giao hàng tốt nhất: {best_total_delivery:.2f} phút")
            print(f"Tỷ lệ giao đúng hạn tốt nhất: {best_metrics['on_time_rate']:.2f}")
            print(f"Tỷ lệ sử dụng tài xế tốt nhất: {best_metrics['driver_utilization']:.2f}")

    if best_metrics is not None and best_metrics['total_deliveries'] == len(orders):
        print("\n" + "="*80)
        print("KẾT QUẢ TỐT NHẤT")
        print("="*80)
        print(f"Vòng lặp: {best_iteration}")
        print(f"Thời gian hoàn thành muộn nhất: {best_latest_arrival_time.strftime('%H:%M:%S')}")
        print(f"Tổng thời gian giao hàng: {best_metrics['total_delivery_time']:.2f} phút")
        print(f"Tỷ lệ giao đúng hạn: {best_metrics['on_time_rate']:.2f} ({best_metrics['on_time_rate']*100:.1f}%)")
        print(f"Số đơn giao trễ: {best_metrics['late_deliveries']}")
        print(f"Tổng số đơn hàng được giao: {best_metrics['total_deliveries']}/{len(orders)}")
        print(f"Số tài xế được sử dụng: {best_metrics['used_drivers']}/{len(drivers)}")
        print(f"Tỷ lệ sử dụng tài xế: {best_metrics['driver_utilization']:.2f}")
        print("\nCHI TIẾT ĐIỀU PHỐI:")
        for driver_id, order_ids in best_assignment.items():
            if order_ids:
                print(f"Tài xế {driver_id}: {len(order_ids)} đơn hàng - {', '.join(map(str, order_ids))}")
        print("\nCHI TIẾT THỜI GIAN GIAO HÀNG:")
        for order in sorted(best_delivered_orders, key=lambda x: x['arrival_time']):
            status = "✓" if order['arrival_time'] <= order['latest_time'] else "✗"
            print(f"{status} Đơn {order['order_id']}: Tài xế {order['driver_id']}, "
                  f"Lấy hàng: {order['pickup_time'].strftime('%H:%M:%S')}, "
                  f"Giao: {order['arrival_time'].strftime('%H:%M:%S')} "
                  f" từ {order['origin_cell']} → {order['destination_cell']})")
    else:
        print("\nKhông tìm thấy kết quả hợp lệ phân công đầy đủ tất cả đơn hàng.")

if __name__ == "__main__":
    asyncio.run(main())