import random
import time
import math
import matplotlib.pyplot as plt

# =========================
# ЧТЕНИЕ ГРАФА (.stp)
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

# =========================
# РАССТОЯНИЯ
# =========================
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
# 1. SA
# =========================
def simulated_annealing(dist, T=1000, alpha=0.995, stopping_T=1e-3, stopping_iter=100000, directed=False):
    start_time = time.time()

    n = len(dist)
    current = list(range(n))
    random.shuffle(current)
    while total_distance(current, dist) == float('inf'):
        random.shuffle(current)

    best = current[:]
    current_cost = total_distance(current, dist)
    best_cost = current_cost

    history = []

    iteration = 0
    best_iter = 0

    while T > stopping_T and iteration < stopping_iter:
        i, j = sorted(random.sample(range(n), 2))
        new_route = current[:]
        new_route[i:j] = reversed(new_route[i:j])
        new_cost = total_distance(new_route, dist)

        if new_cost != float('inf'):
            if new_cost < current_cost or random.random() < math.exp((current_cost - new_cost)/T):
                current = new_route
                current_cost = new_cost
                if current_cost < best_cost:
                    best = current[:]
                    best_cost = current_cost
                    best_iter = iteration

        elapsed = time.time() - start_time
        history.append((elapsed, best_cost if best_cost != float('inf') else None))

        T *= alpha
        iteration += 1

    return best, best_cost, iteration, best_iter, time.time() - start_time, history

# =========================
# 2. FAST SA
# =========================
def fast_simulated_annealing(dist, T=1000, alpha=0.9, stopping_T=1e-3, stopping_iter=100000, directed=False):
    start_time = time.time()

    n = len(dist)
    current = list(range(n))
    random.shuffle(current)
    while total_distance(current, dist) == float('inf'):
        random.shuffle(current)

    best = current[:]
    current_cost = total_distance(current, dist)
    best_cost = current_cost

    history = []

    iteration = 0
    best_iter = 0

    while T > stopping_T and iteration < stopping_iter:
        new_route = current[:]

        if random.random() < 0.5:
            i, j = sorted(random.sample(range(n), 2))
            new_route[i:j] = reversed(new_route[i:j])
        else:
            a, b, c = random.sample(range(n), 3)
            new_route[a], new_route[b], new_route[c] = new_route[c], new_route[a], new_route[b]

        new_cost = total_distance(new_route, dist)

        if new_cost != float('inf'):
            if new_cost < current_cost or random.random() < math.exp((current_cost - new_cost)/T):
                current = new_route
                current_cost = new_cost
                if current_cost < best_cost:
                    best = current[:]
                    best_cost = current_cost
                    best_iter = iteration

        elapsed = time.time() - start_time
        history.append((elapsed, best_cost if best_cost != float('inf') else None))

        T *= alpha
        iteration += 1

    return best, best_cost, iteration, best_iter, time.time() - start_time, history

# =========================
# 3. ACO
# =========================
def ant_colony(dist, n_ants=20, n_iter=100, alpha=1.0, beta=5.0, rho=0.5, Q=100, directed=False):
    start_time = time.time()

    n = len(dist)
    pheromone = [[1.0]*n for _ in range(n)]

    best_cost = float('inf')
    best_route = None
    best_iter = 0

    history = []

    for iteration in range(n_iter):
        all_routes = []
        all_costs = []

        for _ in range(n_ants):
            visited = set()
            route = []
            current = random.randint(0, n-1)
            route.append(current)
            visited.add(current)

            while len(visited) < n:
                candidates = []
                denom = 0
                for j in range(n):
                    if j not in visited and dist[current][j] != float('inf'):
                        tau = pheromone[current][j] ** alpha
                        eta = (1 / dist[current][j]) ** beta
                        val = tau * eta
                        candidates.append((j, val))
                        denom += val

                if not candidates:
                    break

                r = random.random()
                cumulative = 0
                for city, prob in candidates:
                    prob /= denom
                    cumulative += prob
                    if r <= cumulative:
                        next_city = city
                        break

                route.append(next_city)
                visited.add(next_city)
                current = next_city

            if len(route) == n:
                cost = total_distance(route, dist)
                all_routes.append(route)
                all_costs.append(cost)

                if cost < best_cost:
                    best_cost = cost
                    best_route = route
                    best_iter = iteration

        for i in range(n):
            for j in range(n):
                pheromone[i][j] *= (1 - rho)

        for route, cost in zip(all_routes, all_costs):
            if cost > 0:
                deposit = Q / cost
                for i in range(len(route)-1):
                    a, b = route[i], route[i+1]
                    pheromone[a][b] += deposit
                    if not directed:
                        pheromone[b][a] += deposit

        elapsed = time.time() - start_time
        history.append((elapsed, best_cost if best_cost != float('inf') else None))

    return best_route, best_cost, n_iter, best_iter, time.time() - start_time, history

# =========================
# 4. ACO MOD
# =========================
def ant_colony_initial(dist, n_ants=20, n_iter=100, directed=False,
                       alpha=1, beta=2, evaporation=0.5, Q=100):

    start_time = time.time()
    n = len(dist)

    best_cost = float('inf')
    best_route = None
    best_iter = 0

    start_scores = [sum(d for d in dist[i] if d != float('inf')) for i in range(n)]
    start_city = start_scores.index(min(start_scores))

    pheromone = [[1.0 for _ in range(n)] for _ in range(n)]

    history = []

    for iteration in range(n_iter):
        all_routes = []
        all_costs = []

        for _ in range(n_ants):
            route = [start_city]
            visited = set(route)
            current = start_city

            while len(visited) < n:
                candidates = [j for j in range(n)
                              if j not in visited and dist[current][j] != float('inf')]

                if not candidates:
                    break

                probs = []
                total = 0

                for j in candidates:
                    tau = pheromone[current][j] ** alpha
                    eta = (1 / dist[current][j]) ** beta
                    val = tau * eta
                    probs.append(val)
                    total += val

                probs = [p / total for p in probs]
                next_city = random.choices(candidates, weights=probs)[0]

                route.append(next_city)
                visited.add(next_city)
                current = next_city

            if len(route) == n:
                cost = total_distance(route, dist)
                all_routes.append(route)
                all_costs.append(cost)

                if cost < best_cost:
                    best_cost = cost
                    best_route = route
                    best_iter = iteration

        for i in range(n):
            for j in range(n):
                pheromone[i][j] *= (1 - evaporation)

        for route, cost in zip(all_routes, all_costs):
            if cost > 0:
                deposit = Q / cost
                for i in range(len(route) - 1):
                    a, b = route[i], route[i + 1]
                    pheromone[a][b] += deposit
                    if not directed:
                        pheromone[b][a] += deposit

        elapsed = time.time() - start_time
        history.append((elapsed, best_cost if best_cost != float('inf') else None))

    return best_route, best_cost, n_iter, best_iter, time.time() - start_time, history

# =========================
# ГРАФИК (ПО ВРЕМЕНИ)
# =========================
def plot_convergence(histories, title):
    plt.figure(figsize=(10, 6))

    for name, history in histories.items():
        times = [t for t, v in history if v is not None]
        values = [v for t, v in history if v is not None]

        plt.plot(times, values, label=name)

    plt.xlabel("Время (сек)")
    plt.ylabel("Лучшее значение")
    plt.title(f"Сходимость (время): {title}")
    plt.legend()
    plt.grid()

    plt.show()

# =========================
# ЭКСПЕРИМЕНТ
# =========================
def run_experiment(dist, name, directed):
    algorithms = [
        ("SA", simulated_annealing),
        ("Fast SA", fast_simulated_annealing),
        ("ACO", ant_colony),
        ("ACO mod", ant_colony_initial)
    ]

    print(f"\n===== {name} =====")
    print(f"{'Алгоритм':<12} | {'Лучшее':<10} | {'Время (с)':<10} | {'Итерация':<10}")
    print("-"*55)

    histories = {}

    for alg_name, func in algorithms:
        _, best_cost, total_iter, best_iter, t, history = func(dist, directed=directed)

        print(f"{alg_name:<12} | {best_cost:<10.2f} | {t:<10.4f} | {best_iter:<10}")

        histories[alg_name] = history

    plot_convergence(histories, name)

# =========================
# MAIN
# =========================
if __name__ == "__main__":
    berlin = read_stp_graph("berlin52.stp")
    world = read_stp_graph("world666.stp")
    custom = get_custom_graph()

    run_experiment(custom, "Custom Graph", directed=True)
    run_experiment(berlin, "Berlin52", directed=False)
    run_experiment(world, "World666", directed=False)