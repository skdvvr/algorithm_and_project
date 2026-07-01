import random
import time
import math
import itertools
import statistics

# =========================
# ГРАФЫ
# =========================
def read_stp_graph(filename, directed=False):
    with open(filename, "r") as f:
        lines = f.readlines()

    n_nodes = 0
    edges = []

    for line in lines:
        line = line.strip()
        if line.startswith("Nodes"):
            n_nodes = int(line.split()[1])
        elif line.startswith("E"):
            parts = line.split()
            if len(parts) != 4:
                continue
            _, i, j, w = parts
            edges.append((int(i)-1, int(j)-1, float(w)))

    if n_nodes == 0:
        raise ValueError("Не удалось определить количество узлов")
    
    dist = [[float('inf')] * n_nodes for _ in range(n_nodes)]
    for i in range(n_nodes):
        dist[i][i] = 0

    for i, j, w in edges:
        dist[i][j] = w
        if not directed:
            dist[j][i] = w

    return dist

def get_custom_graph():
    n = 6
    dist = [[float('inf')] * n for _ in range(n)]
    for i in range(n):
        dist[i][i] = 0

    dist[0][1] = 3
    dist[1][2] = 8
    dist[2][3] = 1
    dist[3][4] = 1
    dist[4][0] = 3
    dist[0][4] = 1
    dist[4][3] = 3
    dist[3][2] = 8
    dist[2][1] = 3
    dist[1][0] = 3
    dist[5][0] = 3
    dist[5][4] = 4
    dist[5][3] = 5
    dist[5][2] = 3
    dist[2][5] = 1
    dist[5][1] = 3
    dist[1][5] = 3

    return dist

def total_distance(route, dist):
    d = 0
    n = len(route)
    for i in range(n):
        w = dist[route[i]][route[(i+1)%n]]
        if w == float('inf'):
            return float('inf')
        d += w
    return d

# =========================
# АЛГОРИТМЫ
# =========================
def simulated_annealing(dist, T=1000, alpha=0.995, stopping_T=1e-3, stopping_iter=100000):
    n = len(dist)
    current = list(range(n))
    random.shuffle(current)
    while total_distance(current, dist) == float('inf'):
        random.shuffle(current)
    
    best = current[:]
    current_cost = total_distance(current, dist)
    best_cost = current_cost

    iteration = 0
    while T > stopping_T and iteration < stopping_iter:
        i, j = sorted(random.sample(range(n), 2))
        new_route = current[:]
        new_route[i:j] = reversed(new_route[i:j])
        new_cost = total_distance(new_route, dist)
        
        if new_cost == float('inf'):
            T *= alpha
            iteration += 1
            continue
        
        if new_cost < current_cost or random.random() < math.exp((current_cost - new_cost)/T):
            current = new_route
            current_cost = new_cost
            if current_cost < best_cost:
                best = current[:]
                best_cost = current_cost
        
        T *= alpha
        iteration += 1
    
    return best, best_cost

def fast_simulated_annealing(dist, T=1000, alpha=0.9, stopping_T=1e-3, stopping_iter=100000):
    n = len(dist)
    current = list(range(n))
    random.shuffle(current)
    while total_distance(current, dist) == float('inf'):
        random.shuffle(current)
    
    best = current[:]
    current_cost = total_distance(current, dist)
    best_cost = current_cost

    iteration = 0
    while T > stopping_T and iteration < stopping_iter:
        new_route = current[:]
        if random.random() < 0.5:
            i, j = sorted(random.sample(range(n), 2))
            new_route[i:j] = reversed(new_route[i:j])
        else:
            a, b, c = random.sample(range(n), 3)
            new_route[a], new_route[b], new_route[c] = new_route[c], new_route[a], new_route[b]

        new_cost = total_distance(new_route, dist)
        if new_cost == float('inf'):
            iteration += 1
            T *= alpha
            continue

        if new_cost < current_cost or random.random() < math.exp((current_cost - new_cost)/T):
            current = new_route
            current_cost = new_cost
            if current_cost < best_cost:
                best = current[:]
                best_cost = current_cost

        T *= alpha
        iteration += 1

    return best, best_cost

# =========================
# ИССЛЕДОВАНИЕ ПАРАМЕТРОВ
# =========================
def parameter_study(algorithm, dist, param_name, param_values, fixed_params, n_tests=30):
    results = []
    for val in param_values:
        test_costs = []
        test_times = []
        for _ in range(n_tests):
            params = fixed_params.copy()
            params[param_name] = val
            start_time = time.time()
            _, cost = algorithm(dist, **params)
            elapsed = time.time() - start_time
            test_costs.append(cost)
            test_times.append(elapsed)
        mean_cost = statistics.mean(test_costs)
        std_cost = statistics.stdev(test_costs)
        best_cost = min(test_costs)
        mean_time = statistics.mean(test_times)
        results.append((val, mean_cost, std_cost, best_cost, mean_time))
    return results

def print_table(title, results):
    print(f"\n=== {title} ===")
    print(f"{'Param':>10} | {'Mean Cost':>10} | {'Std Cost':>10} | {'Best Cost':>10} | {'Mean Time':>10}")
    print("-"*60)
    for row in results:
        print(f"{row[0]:>10} | {row[1]:>10.2f} | {row[2]:>10.2f} | {row[3]:>10.2f} | {row[4]:>10.4f}")

# =========================
# MAIN
# =========================
if __name__ == "__main__":
    graphs = [
        ("Custom Graph", get_custom_graph()),
        ("Berlin52", read_stp_graph("berlin52.stp")),
        ("World666", read_stp_graph("world666.stp")),
    ]

    algorithms = [
        ("Simulated Annealing", simulated_annealing),
        ("Fast Simulated Annealing", fast_simulated_annealing),
    ]

    # Параметры для исследования
    T_values = [100, 500, 1000]
    alpha_values = [0.90, 0.95, 0.99]

    for graph_name, dist in graphs:
        print(f"\n***** Graph: {graph_name} *****")
        for alg_name, alg_func in algorithms:
            print(f"\n--- Algorithm: {alg_name} ---")
            # Изменяем T
            results_T = parameter_study(alg_func, dist, "T", T_values, {"alpha":0.95, "stopping_T":1e-3, "stopping_iter":10000})
            print_table("Varying T", results_T)
            # Изменяем alpha
            results_alpha = parameter_study(alg_func, dist, "alpha", alpha_values, {"T":1000, "stopping_T":1e-3, "stopping_iter":10000})
            print_table("Varying alpha", results_alpha)