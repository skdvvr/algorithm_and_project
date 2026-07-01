import random
import time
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
# АЛГОРИТМЫ МУРАВЬЕВ
# =========================
def ant_colony(dist, n_ants=20, n_iter=100, alpha=1.0, beta=5.0, rho=0.5, Q=100, directed=False):
    n = len(dist)
    pheromone = [[1.0]*n for _ in range(n)]
    
    best_route = None
    best_cost = float('inf')
    
    for _ in range(n_iter):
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
                        val = (pheromone[current][j] ** alpha) * ((1/dist[current][j]) ** beta)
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
        
        for i in range(n):
            for j in range(n):
                pheromone[i][j] *= (1 - rho)
        
        for route, cost in zip(all_routes, all_costs):
            for i in range(n):
                a = route[i]
                b = route[(i+1)%n]
                pheromone[a][b] += Q / cost
                if not directed:
                    pheromone[b][a] += Q / cost
    
    return best_route, best_cost

def ant_colony_initial(dist, n_ants=20, n_iter=100, alpha=1.0, beta=5.0, rho=0.5, Q=100, directed=False, n_runs=5):
    n = len(dist)
    best_route = None
    best_cost = float('inf')

    start_scores = [sum(d for d in dist[i] if d != float('inf')) for i in range(n)]
    start_city = start_scores.index(min(start_scores))
    
    for _ in range(n_runs):
        pheromone = [[1.0]*n for _ in range(n)]

        for _ in range(n_iter):
            all_routes = []
            all_costs = []

            for _ in range(n_ants):
                visited = set()
                route = [start_city]
                visited.add(start_city)
                current = start_city

                while len(visited) < n:
                    candidates = []
                    denom = 0
                    for j in range(n):
                        if j not in visited and dist[current][j] != float('inf'):
                            val = (pheromone[current][j] ** alpha) * ((1/dist[current][j]) ** beta)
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

            for i in range(n):
                for j in range(n):
                    pheromone[i][j] *= (1 - rho)
            
            for route, cost in zip(all_routes, all_costs):
                for i in range(n):
                    a = route[i]
                    b = route[(i+1)%n]
                    pheromone[a][b] += Q / cost
                    if not directed:
                        pheromone[b][a] += Q / cost

    return best_route, best_cost

# =========================
# ИССЛЕДОВАНИЕ ПАРАМЕТРОВ
# =========================
def parameter_study_ant(algorithm, dist, param_name, param_values, fixed_params, n_tests=30):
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
        ("Ant Colony", ant_colony),
        ("Ant Colony Modified", ant_colony_initial),
    ]

    alpha_values = [0.5, 1.0, 2.0]
    beta_values = [2.0, 5.0, 8.0]
    Q_values = [50, 100, 200]
    rho_values = [0.1, 0.3, 0.5]

    for graph_name, dist in graphs:
        print(f"\n***** Graph: {graph_name} *****")
        for alg_name, alg_func in algorithms:
            print(f"\n--- Algorithm: {alg_name} ---")

            if graph_name == "Custom Graph":
                n_ants_local = 20
                n_iter_local = 100
                n_tests_local = 30
            elif graph_name == "Berlin52":
                n_ants_local = 10
                n_iter_local = 50
                n_tests_local = 5
            else:  # World666
                n_ants_local = 3
                n_iter_local = 10
                n_tests_local = 3

            results_alpha = parameter_study_ant(
                alg_func,
                dist,
                "alpha",
                alpha_values,
                {"beta":5.0, "Q":100, "rho":0.5, "n_ants": n_ants_local, "n_iter": n_iter_local},
                n_tests=n_tests_local
            )
            print_table("Varying alpha (pheromone importance)", results_alpha)

            results_beta = parameter_study_ant(
                alg_func,
                dist,
                "beta",
                beta_values,
                {"alpha":1.0, "Q":100, "rho":0.5, "n_ants": n_ants_local, "n_iter": n_iter_local},
                n_tests=n_tests_local
            )
            print_table("Varying beta (distance importance)", results_beta)

            results_Q = parameter_study_ant(
                alg_func,
                dist,
                "Q",
                Q_values,
                {"alpha":1.0, "beta":5.0, "rho":0.5, "n_ants": n_ants_local, "n_iter": n_iter_local},
                n_tests=n_tests_local
            )
            print_table("Varying Q (pheromone deposit)", results_Q)

            results_rho = parameter_study_ant(
                alg_func,
                dist,
                "rho",
                rho_values,
                {"alpha":1.0, "beta":5.0, "Q":100, "n_ants": n_ants_local, "n_iter": n_iter_local},
                n_tests=n_tests_local
            )
            print_table("Varying rho (pheromone evaporation)", results_rho)