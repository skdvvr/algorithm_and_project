import random
import time
import matplotlib.pyplot as plt
import pandas as pd

# =========================
# Чтение графа
# =========================
def read_stp_graph(filename, directed=False):
    with open(filename, "r") as f:
        lines = f.readlines()

    n_nodes = 0
    edges = []

    for line in lines:
        line = line.strip()
        if not line:
            continue
        if line.startswith("Nodes"):
            n_nodes = int(line.split()[1])
        elif line.startswith("E"):
            parts = line.split()
            if len(parts) < 4:
                continue
            try:
                _, i, j, w = parts[:4]
                edges.append((int(i)-1, int(j)-1, float(w)))
            except:
                continue

    if n_nodes == 0:
        raise ValueError("Не удалось определить количество узлов")

    dist = [[float('inf')]*n_nodes for _ in range(n_nodes)]
    for i in range(n_nodes):
        dist[i][i] = 0

    for i, j, w in edges:
        dist[i][j] = w
        if not directed:
            dist[j][i] = w

    return dist

def get_custom_graph():
    n = 6
    dist = [[float('inf')]*n for _ in range(n)]
    for i in range(n):
        dist[i][i] = 0

    edges = [
        (0,1,3),(1,2,8),(2,3,1),(3,4,1),(4,0,3),
        (0,4,1),(4,3,3),(3,2,8),(2,1,3),(1,0,3),
        (5,0,3),(5,4,4),(5,3,5),(5,2,3),
        (2,5,1),(5,1,3),(1,5,3)
    ]
    for i,j,w in edges:
        dist[i][j] = w
    return dist
def is_connected(dist):
    n = len(dist)
    visited = [False] * n

    def dfs(u):
        visited[u] = True
        for v in range(n):
            if dist[u][v] != float('inf') and not visited[v]:
                dfs(v)

    dfs(0)
    return all(visited)
# =========================
# Стоимость маршрута
# =========================
def total_distance(route, dist):
    d = 0
    for i in range(len(route)):
        w = dist[route[i]][route[(i+1)%len(route)]]
        if w == float('inf'):
            return float('inf')
        d += w
    return d

# =========================
# Генераторы алгоритмов
# =========================
def sa_generator(dist):
    n = len(dist)
    current = list(range(n))
    random.shuffle(current)
    while total_distance(current, dist) == float('inf'):
        random.shuffle(current)
    current_cost = total_distance(current, dist)
    best_cost = current_cost
    T = 1000
    while True:
        i,j = sorted(random.sample(range(n),2))
        new = current[:]
        new[i:j] = reversed(new[i:j])
        new_cost = total_distance(new, dist)
        if new_cost != float('inf'):
            if new_cost < current_cost or random.random() < (2.71828 ** ((current_cost - new_cost)/T)):
                current = new
                current_cost = new_cost
        if current_cost < best_cost:
            best_cost = current_cost
        T *= 0.995
        yield current_cost, best_cost  # возвращаем текущую и лучшую стоимость

def fast_sa_generator(dist):
    n = len(dist)
    current = list(range(n))
    random.shuffle(current)
    while total_distance(current, dist) == float('inf'):
        random.shuffle(current)
    current_cost = total_distance(current, dist)
    best_cost = current_cost
    T = 1000
    while True:
        new = current[:]
        if random.random() < 0.5:
            i,j = sorted(random.sample(range(n),2))
            new[i:j] = reversed(new[i:j])
        else:
            a,b,c = random.sample(range(n),3)
            new[a],new[b],new[c] = new[c],new[a],new[b]
        new_cost = total_distance(new, dist)
        if new_cost != float('inf'):
            if new_cost < current_cost or random.random() < (2.71828 ** ((current_cost - new_cost)/T)):
                current = new
                current_cost = new_cost
        if current_cost < best_cost:
            best_cost = current_cost
        T *= 0.995
        yield current_cost, best_cost  # возвращаем текущую и лучшую стоимость

def aco_generator(dist, n_ants=10, alpha=1.0, beta=5.0, rho=0.5, Q=100):
    n = len(dist)
    pheromone = [[1.0]*n for _ in range(n)]
    best_cost = float('inf')

    while True:
        all_routes = []
        all_costs = []

        # строим решения
        for _ in range(n_ants):
            current = random.randint(0, n-1)
            route = [current]
            visited = set(route)

            while len(route) < n:
                probs = []
                denom = 0

                for j in range(n):
                    if j not in visited and dist[current][j] != float('inf'):
                        val = (pheromone[current][j] ** alpha) * ((1/dist[current][j]) ** beta)
                        probs.append((j, val))
                        denom += val

                if not probs:
                    break

                r = random.random()
                cumulative = 0
                for city, val in probs:
                    cumulative += val / denom
                    if r <= cumulative:
                        next_city = city
                        break

                route.append(next_city)
                visited.add(next_city)
                current = next_city

            if len(route) < n:
                continue  # маршрут неполный — пропускаем
            cost = total_distance(route, dist)
            all_routes.append(route)
            all_costs.append(cost)

            if cost < best_cost:
                best_cost = cost

        # испарение
        for i in range(n):
            for j in range(n):
                pheromone[i][j] *= (1 - rho)

        # обновление
        for route, cost in zip(all_routes, all_costs):
            for i in range(n):
                a = route[i]
                b = route[(i+1)%n]
                pheromone[a][b] += Q / cost
                pheromone[b][a] += Q / cost

        yield best_cost

def aco_init_generator(dist, n_ants=10, alpha=1.0, beta=5.0, rho=0.5, Q=100):
    n = len(dist)

    # выбираем стартовую вершину
    scores = [sum(d for d in row if d != float('inf')) for row in dist]
    start = scores.index(min(scores))

    pheromone = [[1.0]*n for _ in range(n)]
    best_cost = float('inf')

    while True:
        all_routes = []
        all_costs = []

        for _ in range(n_ants):
            current = start
            route = [current]
            visited = {current}

            while len(route) < n:
                probs = []
                denom = 0

                for j in range(n):
                    if j not in visited and dist[current][j] != float('inf'):
                        val = (pheromone[current][j] ** alpha) * ((1/dist[current][j]) ** beta)
                        probs.append((j, val))
                        denom += val

                if not probs:
                    break

                r = random.random()
                cumulative = 0
                for city, val in probs:
                    cumulative += val / denom
                    if r <= cumulative:
                        next_city = city
                        break

                route.append(next_city)
                visited.add(next_city)
                current = next_city

            if len(route) < n:
                continue  # маршрут неполный — пропускаем
            cost = total_distance(route, dist)
            all_routes.append(route)
            all_costs.append(cost)

            if cost < best_cost:
                best_cost = cost

        # испарение
        for i in range(n):
            for j in range(n):
                pheromone[i][j] *= (1 - rho)

        # обновление
        for route, cost in zip(all_routes, all_costs):
            for i in range(n):
                a = route[i]
                b = route[(i+1)%n]
                pheromone[a][b] += Q / cost
                pheromone[b][a] += Q / cost

        yield best_cost

# =========================
# Эксперимент на графе
# =========================
def run_experiment(dist, name, known_optimum, max_iters=10000):
    algorithms = {
        "SA": sa_generator(dist),
        "Fast SA": fast_sa_generator(dist),
        "ACO": aco_generator(dist),
        "ACO Init": aco_init_generator(dist)
    }

    histories = {k: [] for k in algorithms}
    best_values = {k: float('inf') for k in algorithms}
    iterations = {k: 0 for k in algorithms}
    reached_optimum = {k: False for k in algorithms}

    start_time = time.time()
    stop_time = None

    step = 1
    if len(dist) > 50:  # условие для больших графов
        step = 1000     # сохраняем каждое 1000-е значение

    # в run_experiment
    for _ in range(max_iters):
        stop_loop = False
        for alg_name, gen in algorithms.items():
            val = next(gen)
            if isinstance(val, tuple):
                current_val, best_val = val
                if iterations[alg_name] % step == 0 or len(histories[alg_name]) == 0:
                    histories[alg_name].append(current_val)
                if best_val < best_values[alg_name]:
                    best_values[alg_name] = best_val
            else:
                if iterations[alg_name] % step == 0 or len(histories[alg_name]) == 0:
                    histories[alg_name].append(val)
                if val < best_values[alg_name]:
                    best_values[alg_name] = val
            iterations[alg_name] += 1
            if best_values[alg_name] <= known_optimum:
                reached_optimum[alg_name] = True
                stop_loop = True
        if stop_loop:
            stop_time = time.time() - start_time
            break

    if stop_time is None:
        stop_time = time.time() - start_time

    # Таблица
    data = []
    for alg in algorithms:
        data.append([
            alg,
            best_values[alg],
            iterations[alg],
            reached_optimum[alg],
            round(stop_time,4)
        ])
    df = pd.DataFrame(data, columns=["Algorithm","Best Cost","Iterations","Reached Optimum","Time (s)"])
    print(f"\n=== {name} ===")
    print(df)

    # График сходимости
    plt.figure(figsize=(8,5))
    for k,v in histories.items():
        plt.plot(v, label=k)
    plt.xlabel("Iterations")
    plt.ylabel("Cost")
    plt.title(name)
    plt.legend()
    plt.grid()
    plt.show()

# =========================
# MAIN
# =========================
if __name__ == "__main__":
    # Custom Graph
    dist = get_custom_graph()
    if not is_connected(dist):
        print("Custom Graph не связный! Исправьте ребра.")
    else:
        run_experiment(dist, "Custom Graph", known_optimum=14, max_iters=500)

    # Berlin52
    dist = read_stp_graph("berlin52.stp")
    if not is_connected(dist):
        print("Berlin52 не связный! Исправьте граф.")
    else:
        run_experiment(dist, "Berlin52", known_optimum=1957, max_iters=2000000)

    # World666
    dist = read_stp_graph("world666.stp")
    if not is_connected(dist):
        print("World666 не связный! Исправьте граф.")
    else:
        run_experiment(dist, "World666", known_optimum=2643296, max_iters=500000)