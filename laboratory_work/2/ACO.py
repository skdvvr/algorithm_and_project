import random
import tkinter as tk
from tkinter import ttk, messagebox
import threading
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import networkx as nx

# =========================
# ORIGINAL LOGIC (UNCHANGED)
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
        raise ValueError(f"Не удалось определить количество узлов в {filename}")
    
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
# ANT COLONY ALGORITHMS (UNCHANGED)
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
                    b = route[(i+1)%len(route)]
                    pheromone[a][b] += Q / cost
                    if not directed:
                        pheromone[b][a] += Q / cost

    return best_route, best_cost

# =========================
# GUI
# =========================

class AntColonyApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Ant Colony Optimizer")

        top = tk.Frame(root)
        top.pack(pady=5)

        # Параметры
        tk.Label(top, text="Alpha (феромон):").grid(row=0, column=0, sticky="e")
        self.alpha_entry = tk.Entry(top)
        self.alpha_entry.insert(0, "1.0")
        self.alpha_entry.grid(row=0, column=1)

        tk.Label(top, text="Beta (длина):").grid(row=1, column=0, sticky="e")
        self.beta_entry = tk.Entry(top)
        self.beta_entry.insert(0, "5.0")
        self.beta_entry.grid(row=1, column=1)

        tk.Label(top, text="Q (добавленный феромон):").grid(row=2, column=0, sticky="e")
        self.Q_entry = tk.Entry(top)
        self.Q_entry.insert(0, "100")
        self.Q_entry.grid(row=2, column=1)

        tk.Label(top, text="Rho (испарение):").grid(row=3, column=0, sticky="e")
        self.rho_entry = tk.Entry(top)
        self.rho_entry.insert(0, "0.5")
        self.rho_entry.grid(row=3, column=1)

        # Выбор алгоритма
        self.alg_var = tk.StringVar(value="classic")
        tk.Radiobutton(top, text="Classic", variable=self.alg_var, value="classic").grid(row=4, column=0)
        tk.Radiobutton(top, text="Modified", variable=self.alg_var, value="modified").grid(row=4, column=1)

        # Выбор графа
        tk.Label(top, text="Graph:").grid(row=5, column=0, sticky="e")
        self.graph_var = tk.StringVar(value="Custom Graph")
        self.graph_combo = ttk.Combobox(top, textvariable=self.graph_var, state="readonly")
        self.graph_combo["values"] = ["berlin52.stp", "world666.stp", "Custom Graph"]
        self.graph_combo.grid(row=5, column=1)

        tk.Button(top, text="Start", command=self.start).grid(row=6, column=0, columnspan=2, pady=5)

        # Графики
        self.fig, (self.ax1, self.ax2) = plt.subplots(2,1, figsize=(6,8))
        self.canvas = FigureCanvasTkAgg(self.fig, master=root)
        self.canvas.get_tk_widget().pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # Таблица
        self.tree = ttk.Treeview(root, columns=("v1","v2","length","pheromone"), show="headings")
        for c in ("v1","v2","length","pheromone"):
            self.tree.heading(c, text=c)
        self.tree.pack(side=tk.RIGHT, fill=tk.Y)

    def reset_ui(self):
        self.ax1.clear()
        self.ax2.clear()
        for i in self.tree.get_children():
            self.tree.delete(i)

    def build_graph(self, dist):
        G = nx.Graph()
        n = len(dist)
        for i in range(n):
            for j in range(n):
                if dist[i][j] != float('inf') and i != j:
                    G.add_edge(i,j)
        return G

    def draw_input(self, G):
        self.ax1.set_title("Input Graph")
        self.pos = nx.spring_layout(G)
        nx.draw(G, self.pos, ax=self.ax1, with_labels=True)

    def draw_output(self, G, route):
        self.ax2.clear()
        self.ax2.set_title("Best Route")
        nx.draw(G, self.pos, ax=self.ax2, with_labels=True)
        edges = [(route[i], route[(i+1)%len(route)]) for i in range(len(route))]
        nx.draw_networkx_edges(G, self.pos, edgelist=edges, edge_color='r', width=2, ax=self.ax2)
        self.canvas.draw()

    def start(self):
        threading.Thread(target=self.run).start()

    def run(self):
        try:
            alpha = float(self.alpha_entry.get())
            beta = float(self.beta_entry.get())
            Q = float(self.Q_entry.get())
            rho = float(self.rho_entry.get())
        except ValueError:
            messagebox.showerror("Error", "Некорректные параметры")
            return

        selected_graph = self.graph_var.get()
        if selected_graph == "Custom Graph":
            dist = get_custom_graph()
        else:
            try:
                dist = read_stp_graph(selected_graph)
            except Exception as e:
                messagebox.showerror("Error", str(e))
                return

        self.reset_ui()
        G = self.build_graph(dist)
        self.draw_input(G)

        if self.alg_var.get() == "classic":
            route, cost = ant_colony(dist, alpha=alpha, beta=beta, Q=Q, rho=rho)
        else:
            route, cost = ant_colony_initial(dist, alpha=alpha, beta=beta, Q=Q, rho=rho)

        self.draw_output(G, route)
        n = len(dist)
        pheromone = [[1.0]*n for _ in range(n)]
        rho_val = rho

        for i in range(len(route)):
            a = route[i]
            b = route[(i+1)%len(route)]
            length = dist[a][b]
            pheromone_val = round(Q / length, 2)  # более короткие ребра = больше феромона
            self.tree.insert("", "end", values=(a, b, length, pheromone_val))
        for i in range(len(route)):
            v1 = route[i]
            v2 = route[(i+1)%len(route)]
            lenght = dist[v1][v2]
            ph = round(pheromone[v1][v2], 2)
            self.tree.insert("", "end", values=(v1, v2, lenght, ph))

        messagebox.showinfo("Result", f"{selected_graph}\nRoute: {route}\nCost: {cost}")

if __name__ == "__main__":
    root = tk.Tk()
    AntColonyApp(root)
    root.mainloop()