import random
import tkinter as tk
from tkinter import ttk, messagebox
import threading
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import networkx as nx

# =========================
# GRAPH FUNCTIONS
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
# SIMULATED ANNEALING
# =========================

def simulated_annealing(dist, T=1000, alpha=0.995, stopping_T=1e-3, stopping_iter=100000, directed=False):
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
        
        if new_cost < current_cost or random.random() < (2.71828 ** ((current_cost - new_cost)/T)):
            current = new_route
            current_cost = new_cost
            if current_cost < best_cost:
                best = current[:]
                best_cost = current_cost
        
        T *= alpha
        iteration += 1
    
    return best, best_cost

def fast_simulated_annealing(dist, T=1000, alpha=0.9, stopping_T=1e-3, stopping_iter=100000, directed=False):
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

        if new_cost < current_cost or random.random() < (2.71828 ** ((current_cost - new_cost)/T)):
            current = new_route
            current_cost = new_cost
            if current_cost < best_cost:
                best = current[:]
                best_cost = current_cost

        T *= alpha
        iteration += 1

    return best, best_cost

# =========================
# GUI
# =========================

class App:
    def __init__(self, root):
        self.root = root
        self.root.title("Simulated Annealing Visualizer")

        top = tk.Frame(root)
        top.pack(pady=5)

        tk.Label(top, text="T:").grid(row=0, column=0)
        self.temp = tk.Entry(top); self.temp.insert(0, "1000"); self.temp.grid(row=0, column=1)

        tk.Label(top, text="Alpha:").grid(row=1, column=0)
        self.alpha = tk.Entry(top); self.alpha.insert(0, "0.995"); self.alpha.grid(row=1, column=1)

        # algorithm choice
        self.alg_var = tk.StringVar(value="classic")
        tk.Radiobutton(top, text="Classic", variable=self.alg_var, value="classic").grid(row=2, column=0)
        tk.Radiobutton(top, text="Fast", variable=self.alg_var, value="fast").grid(row=2, column=1)

        # graph choice
        tk.Label(top, text="Graph:").grid(row=3, column=0)
        self.graph_var = tk.StringVar(value="Custom Graph")
        self.graph_combo = ttk.Combobox(top, textvariable=self.graph_var, state="readonly")
        self.graph_combo["values"] = ["berlin52.stp", "world666.stp", "Custom Graph"]
        self.graph_combo.grid(row=3, column=1)

        tk.Button(top, text="Старт", command=self.start).grid(row=4, column=0, columnspan=2, pady=5)

        # graphs
        self.fig, (self.ax1, self.ax2) = plt.subplots(2, 1, figsize=(6, 8))
        self.canvas = FigureCanvasTkAgg(self.fig, master=root)
        self.canvas.get_tk_widget().pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # table
        self.tree = ttk.Treeview(root, columns=("v1","v2","w"), show="headings")
        for c in ("v1","v2","w"): self.tree.heading(c, text=c)
        self.tree.pack(side=tk.RIGHT, fill=tk.Y)

    def reset_ui(self):
        self.ax1.clear(); self.ax2.clear()
        for i in self.tree.get_children(): self.tree.delete(i)

    def build_graph(self, dist):
        G = nx.Graph()
        n = len(dist)
        for i in range(n):
            for j in range(n):
                if dist[i][j] != float('inf') and i != j:
                    G.add_edge(i, j)
        return G

    def draw_input(self, G):
        self.ax1.set_title("Input")
        self.pos = nx.spring_layout(G)
        nx.draw(G, self.pos, ax=self.ax1, with_labels=True)

    def draw_output(self, G, route):
        self.ax2.clear()
        self.ax2.set_title("Output")
        nx.draw(G, self.pos, ax=self.ax2, with_labels=True)
        edges = [(route[i], route[(i+1)%len(route)]) for i in range(len(route))]
        nx.draw_networkx_edges(G, self.pos, edgelist=edges, edge_color='r', width=2, ax=self.ax2)
        self.canvas.draw()

    def start(self):
        threading.Thread(target=self.run).start()

    def run(self):
        try:
            T = float(self.temp.get())
            alpha = float(self.alpha.get())
        except ValueError:
            messagebox.showerror("Error", "Некорректные параметры")
            return

        # выбор графа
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
            route, cost = simulated_annealing(dist, T, alpha)
        else:
            route, cost = fast_simulated_annealing(dist, T, alpha)

        self.draw_output(G, route)
        for i in range(len(route)):
            v1 = route[i]; v2 = route[(i+1)%len(route)]
            self.tree.insert("", "end", values=(v1, v2, dist[v1][v2]))

        messagebox.showinfo("Result", f"Graph: {selected_graph}\nRoute: {route}\nCost: {cost}")

if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()