import random
import pandas as pd
from datetime import datetime, timedelta

# LOAD DATA
orders = pd.read_csv(r"C:\Users\lenovo\Documents\NCKH\dataset\orders.csv")
orders = orders.dropna(subset=['order_id'])
orders["latest_time"] = pd.to_datetime(orders["latest_time"], format="%m/%d/%Y %H:%M")

drivers = pd.read_csv(r"C:\Users\lenovo\Documents\NCKH\dataset\drivers.csv")
travel_df = pd.read_csv(r"C:\Users\lenovo\Documents\NCKH\dataset\travel_time.csv", index_col=0)

order_ids = orders["order_id"].tolist()
driver_ids = drivers["driver_id"].tolist()
driver_places = dict(zip(drivers["driver_id"], drivers["current_place"]))
order_origins = dict(zip(orders["order_id"], orders["origin_cell"]))
order_dests = dict(zip(orders["order_id"], orders["destination_cell"]))
order_deadlines = dict(zip(orders["order_id"], orders["latest_time"]))
order_weights = dict(zip(orders["order_id"], orders["weight"]))
driver_capacities = dict(zip(drivers["driver_id"], drivers["maximum_load"]))
drivers["timestamp"] = pd.to_datetime(drivers["timestamp"])
driver_start_times = dict(zip(drivers["driver_id"], drivers["timestamp"]))


# Tạo travel time matrix
travel_matrix = pd.DataFrame(index=driver_ids, columns=order_ids)
for d in driver_ids:
    from_cell = driver_places[d]
    for o in order_ids:
        to_cell = order_origins[o]
        travel_matrix.loc[d, o] = travel_df.loc[from_cell, to_cell]
travel_times = travel_matrix.to_numpy().astype(float)

# FITNESS FUNCTION
def fitness_function(individual):
    driver_finish_times = {d: driver_start_times[d] for d in driver_ids}
    driver_loads = {d: 0 for d in driver_ids}
    driver_current_location = {d: driver_places[d] for d in driver_ids}

    for order_idx, driver_id in enumerate(individual):
        o = order_ids[order_idx]
        if driver_loads[driver_id] + order_weights[o] > driver_capacities[driver_id]:
            return float('inf')
        travel_to_origin = travel_df.loc[driver_current_location[driver_id], order_origins[o]]
        travel_origin_dest = travel_df.loc[order_origins[o], order_dests[o]]
        total_time_min = travel_to_origin + travel_origin_dest
        total_time = timedelta(minutes=total_time_min)
        start_time = driver_finish_times[driver_id]
        finish_time = start_time + total_time
        if finish_time > order_deadlines[o]:
            return float('inf')
        driver_finish_times[driver_id] = finish_time
        driver_loads[driver_id] += order_weights[o]
        driver_current_location[driver_id] = order_dests[o]

    # Lấy tài xế kết thúc muộn nhất
    latest_driver = max(driver_finish_times, key=driver_finish_times.get)
    latest_finish = driver_finish_times[latest_driver]
    start_time_latest_driver = driver_start_times[latest_driver]

    makespan = latest_finish - start_time_latest_driver
    return makespan.total_seconds() / 60

# INITIAL POPULATION
def create_initial_population(population_size):
    population = []
    for _ in range(population_size):
        individual = [random.choice(driver_ids) for _ in order_ids]
        if fitness_function(individual) != float('inf'):
            population.append(individual)
    while len(population) < population_size:
        individual = [random.choice(driver_ids) for _ in order_ids]
        if fitness_function(individual) != float('inf'):
            population.append(individual)
    return population

# SELECTION FUNCTION (Tournament Selection)
def selection(population, fitnesses, tournament_size=3):
    selected = []
    for _ in range(len(population)):
        tournament = random.sample(list(zip(population, fitnesses)), tournament_size)
        winner = min(tournament, key=lambda x: x[1])[0]  # Minimize makespan
        selected.append(winner)
    return selected

# CROSSOVER FUNCTION (Single offspring)
def crossover(parent1, parent2):
    point = random.randint(1, len(parent1) - 1)
    child = parent1[:point] + parent2[point:]
    if fitness_function(child) == float('inf'):
        child = repair_individual(child)
    return child if child else parent1

# MUTATION FUNCTION
def mutation(individual, mutation_rate=0.02):
    result = individual.copy()
    for i in range(len(result)):
        if random.random() < mutation_rate:
            result[i] = random.choice(driver_ids)
    if fitness_function(result) == float('inf'):
        result = repair_individual(result)
    return result if result else individual

# REPAIR FUNCTION
def repair_individual(individual):
    driver_finish_times = {d: driver_start_times[d] for d in driver_ids}
    driver_loads = {d: 0 for d in driver_ids}
    driver_current_location = {d: driver_places[d] for d in driver_ids}

    for i, o in enumerate(order_ids):
        driver_id = individual[i]
        valid = True

        if driver_loads[driver_id] + order_weights[o] > driver_capacities[driver_id]:
            valid = False
        travel_to_origin = travel_times[driver_ids.index(driver_id)][i]
        travel_origin_dest = travel_df.loc[order_origins[o], order_dests[o]]
        total_time_min = travel_to_origin + travel_origin_dest
        total_time = timedelta(minutes=total_time_min)
        start_time = driver_finish_times[driver_id]
        finish_time = start_time + total_time
        if finish_time > order_deadlines[o]:
            valid = False

        if not valid:
            valid_drivers = []
            for d in driver_ids:
                if driver_loads[d] + order_weights[o] <= driver_capacities[d]:
                    travel_to_origin = travel_df.loc[driver_current_location[d], order_origins[o]]
                    travel_origin_dest = travel_df.loc[order_origins[o], order_dests[o]]
                    total_time = timedelta(minutes=travel_to_origin + travel_origin_dest)
                    if driver_finish_times[d] + total_time <= order_deadlines[o]:
                        valid_drivers.append(d)
            if valid_drivers:
                individual[i] = random.choice(valid_drivers)
            else:
                return None

        driver_loads[driver_id] += order_weights[o]
        driver_finish_times[driver_id] += total_time
        driver_current_location[driver_id] = order_dests[o]

    return individual

# MAIN GENETIC ALGORITHM
def genetic_algorithm(population_size, generations, mutation_rate=0.05):
    population = create_initial_population(population_size)
    best_individuals = []

    for generation in range(generations):
        fitnesses = [fitness_function(ind) for ind in population]
        best_individual = min(population, key=fitness_function)
        best_fitness = fitness_function(best_individual)
        best_individuals.append((best_individual, best_fitness))

        selected = selection(population, fitnesses)
        next_population = [best_individual]

        while len(next_population) < population_size:
            parent1 = random.choice(selected)
            parent2 = random.choice(selected)
            child = crossover(parent1, parent2)
            if child and fitness_function(child) != float('inf'):
                next_population.append(mutation(child, mutation_rate))

        while len(next_population) < population_size:
            individual = [random.choice(driver_ids) for _ in order_ids]
            if fitness_function(individual) != float('inf'):
                next_population.append(individual)

        population = next_population[:population_size]

    best_individual = min(population, key=fitness_function)
    return best_individual, best_individuals

# ANALYZE BEST INDIVIDUAL
def analyze_best_individual(individual, generation):
    driver_finish_times = {d: driver_start_times[d] for d in driver_ids}
    driver_orders = {d: [] for d in driver_ids}
    driver_current_location = {d: driver_places[d] for d in driver_ids}
    driver_loads = {d: 0 for d in driver_ids}
    makespan = fitness_function(individual)

    print(f"Generation {generation}, Makespan: {makespan:.2f} mins")
    for order_idx, driver_id in enumerate(individual):
        o = order_ids[order_idx]
        print(f"Assigned: Order {o} -> Driver {driver_id}")
        travel_to_origin = travel_df.loc[driver_current_location[driver_id], order_origins[o]]
        travel_origin_dest = travel_df.loc[order_origins[o], order_dests[o]]
        total_time = timedelta(minutes=travel_to_origin + travel_origin_dest)
        driver_finish_times[driver_id] += total_time
        driver_current_location[driver_id] = order_dests[o]
        driver_loads[driver_id] += order_weights[o]
        driver_orders[driver_id].append(o)

    # In tài xế kết thúc muộn nhất
    latest_driver = max(driver_finish_times, key=driver_finish_times.get)
    print(f"\nDriver {latest_driver} finished last at {driver_finish_times[latest_driver]}")
    print(f"Driver {latest_driver} started at {driver_start_times[latest_driver]}")
    print(f"→ Makespan (this driver): {makespan:.2f} mins")

    print(f"\nGeneration completed! Makespan: {makespan:.2f} mins")

# RUN THE ALGORITHM
if __name__ == "__main__":
    POPULATION_SIZE = 20
    GENERATIONS = 3000
    MUTATION_RATE = 0.05

    best_solution, best_individuals = genetic_algorithm(POPULATION_SIZE, GENERATIONS, MUTATION_RATE)
    analyze_best_individual(best_solution, GENERATIONS)
