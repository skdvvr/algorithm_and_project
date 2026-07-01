import random
import time
import matplotlib.pyplot as plt
import pandas as pd

# =========================
# Графы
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
    dist = [[float('inf')]*n_nodes for _ in range(n_nodes)]
    for i in range(n_nodes):
        dist[i][i] = 0
    for i,j,w in edges:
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

# =========================
# Расстояние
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
# Генераторы алгоритмов для истории
# =========================
def sa_generator(dist, T=1000, alpha=0.995, stopping_T=1e-3, stopping_iter=10000):
    n = len(dist)
    current = list(range(n))
    random.shuffle(current)
    while total_distance(current, dist) == float('inf'):
        random.shuffle(current)
    current_cost = total_distance(current, dist)
    best_cost = current_cost
    iteration = 0
    while iteration < stopping_iter and T > stopping_T:
        i,j = sorted(random.sample(range(n),2))
        new_route = current[:]
        new_route[i:j] = reversed(new_route[i:j])
        new_cost = total_distance(new_route, dist)
        if new_cost != float('inf'):
            if new_cost < current_cost or random.random() < (2.71828 ** ((current_cost-new_cost)/T)):
                current = new_route
                current_cost = new_cost
                if current_cost < best_cost:
                    best_cost = current_cost
        iteration += 1
        T *= alpha
        yield best_cost

def fast_sa_generator(dist, T=1000, alpha=0.9, stopping_T=1e-3, stopping_iter=10000):
    n = len(dist)
    current = list(range(n))
    random.shuffle(current)
    while total_distance(current, dist) == float('inf'):
        random.shuffle(current)
    current_cost = total_distance(current, dist)
    best_cost = current_cost
    iteration = 0
    while iteration < stopping_iter and T > stopping_T:
        new_route = current[:]
        if random.random() < 0.5:
            i,j = sorted(random.sample(range(n),2))
            new_route[i:j] = reversed(new_route[i:j])
        else:
            a,b,c = random.sample(range(n),3)
            new_route[a],new_route[b],new_route[c] = new_route[c],new_route[a],new_route[b]
        new_cost = total_distance(new_route, dist)
        if new_cost != float('inf'):
            if new_cost < current_cost or random.random() < (2.71828 ** ((current_cost-new_cost)/T)):
                current = new_route
                current_cost = new_cost
                if current_cost < best_cost:
                    best_cost = current_cost
        iteration += 1
        T *= alpha
        yield best_cost

def aco_generator(dist, n_ants=10, n_iter=100, alpha=1.0, beta=5.0, rho=0.5, Q=100):
    n = len(dist)
    pheromone = [[1.0]*n for _ in range(n)]
    best_cost = float('inf')
    for _ in range(n_iter):
        all_routes = []
        all_costs = []
        for _ in range(n_ants):
            route = [random.randint(0,n-1)]
            visited = set(route)
            while len(route)<n:
                probs=[]
                denom=0
                current = route[-1]
                for j in range(n):
                    if j not in visited and dist[current][j]!=float('inf'):
                        val = (pheromone[current][j]**alpha)*((1/dist[current][j])**beta)
                        probs.append((j,val))
                        denom+=val
                if not probs:
                    break
                r=random.random()
                cumulative=0
                for city,val in probs:
                    cumulative += val/denom
                    if r<=cumulative:
                        next_city=city
                        break
                route.append(next_city)
                visited.add(next_city)
            if len(route)==n:
                cost=total_distance(route,dist)
                all_routes.append(route)
                all_costs.append(cost)
                if cost<best_cost:
                    best_cost=cost
        # испарение
        for i in range(n):
            for j in range(n):
                pheromone[i][j]*=(1-rho)
        # обновление
        for route,cost in zip(all_routes,all_costs):
            for i in range(n):
                a=route[i]
                b=route[(i+1)%n]
                pheromone[a][b]+=Q/cost
                pheromone[b][a]+=Q/cost
        yield best_cost

def aco_init_generator(dist, n_ants=10, n_iter=100, alpha=1.0, beta=5.0, rho=0.5, Q=100):
    n=len(dist)
    start_scores=[sum(d for d in dist[i] if d!=float('inf')) for i in range(n)]
    start_city=start_scores.index(min(start_scores))
    pheromone=[[1.0]*n for _ in range(n)]
    best_cost=float('inf')
    for _ in range(n_iter):
        all_routes=[]
        all_costs=[]
        for _ in range(n_ants):
            route=[start_city]
            visited={start_city}
            current=start_city
            while len(route)<n:
                candidates=[]
                denom=0
                for j in range(n):
                    if j not in visited and dist[current][j]!=float('inf'):
                        val=(pheromone[current][j]**alpha)*((1/dist[current][j])**beta)
                        candidates.append((j,val))
                        denom+=val
                if not candidates:
                    break
                r=random.random()
                cumulative=0
                for city,val in candidates:
                    cumulative+=val/denom
                    if r<=cumulative:
                        next_city=city
                        break
                route.append(next_city)
                visited.add(next_city)
                current=next_city
            if len(route)==n:
                cost=total_distance(route,dist)
                all_routes.append(route)
                all_costs.append(cost)
                if cost<best_cost:
                    best_cost=cost
        # испарение
        for i in range(n):
            for j in range(n):
                pheromone[i][j]*=(1-rho)
        # обновление
        for route,cost in zip(all_routes,all_costs):
            for i in range(n):
                a=route[i]
                b=route[(i+1)%n]
                pheromone[a][b]+=Q/cost
                pheromone[b][a]+=Q/cost
        yield best_cost

# =========================
# Основной эксперимент
# =========================
def run_experiment(dist, name, max_iters=200):
    import time
    algorithms = {
        "SA": sa_generator(dist, stopping_iter=max_iters),
        "Fast SA": fast_sa_generator(dist, stopping_iter=max_iters),
        "ACO": aco_generator(dist, n_iter=max_iters),
        "ACO Init": aco_init_generator(dist, n_iter=max_iters)
    }
    histories = {k: [] for k in algorithms}
    times = {}
    iterations_count = {}
    best_values = {}
    
    for alg_name, gen in algorithms.items():
        start = time.time()
        best_val = None
        count = 0
        for val in gen:
            histories[alg_name].append(val)
            count+=1
            if best_val is None or val<best_val:
                best_val=val
            if count>=max_iters:
                break
        times[alg_name]=round(time.time()-start,4)
        iterations_count[alg_name]=count
        best_values[alg_name]=best_val
    
    # Таблица результатов
    df = pd.DataFrame({
        "Algorithm": list(algorithms.keys()),
        "Best Cost": [best_values[a] for a in algorithms],
        "Iterations": [iterations_count[a] for a in algorithms],
        "Time (s)": [times[a] for a in algorithms]
    })
    print(f"\n=== Results for {name} ===")
    print(df)
    
    # График сходимости
    plt.figure(figsize=(8,5))
    for k,v in histories.items():
        plt.plot(v, label=k)
    plt.xlabel("Iterations")
    plt.ylabel("Best Cost")
    plt.title(f"Convergence: {name}")
    plt.legend()
    plt.grid()
    plt.show()

# =========================
# MAIN
# =========================
if __name__ == "__main__":
    graphs = [
        ("Custom Graph", get_custom_graph()),
        ("Berlin52", read_stp_graph("berlin52.stp")),
        ("World666", read_stp_graph("world666.stp"))
    ]
    
    for name, dist in graphs:
        run_experiment(dist, name, max_iters=500)