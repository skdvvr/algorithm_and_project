import random
import tkinter as tk
from tkinter import ttk, messagebox
import matplotlib.pyplot as plt
import numpy as np

n = 2  

def objective_function(x):
    return 0.5 * sum([xi**4 - 16*xi**2 + 5*xi for xi in x])


def create_particles(pop_size, n, min_x, max_x):
    particles = []
    for _ in range(pop_size):
        position = [random.uniform(min_x, max_x) for _ in range(n)]
        velocity = [random.uniform(-1,1) for _ in range(n)]
        particles.append({
            'pos': position,
            'vel': velocity,
            'pbest': position[:],
            'pbest_val': objective_function(position)
        })
    return particles

#classic pso
def pso_classic(particles, iterations, w, c1, c2, min_x, max_x, callback=None):
    gbest = min(particles, key=lambda p: p['pbest_val'])
    gbest_pos = gbest['pbest'][:]
    gbest_val = gbest['pbest_val']

    history = []

    for it in range(iterations):
        for p in particles:
            for i in range(n):
                r1, r2 = random.random(), random.random()
                p['vel'][i] = w*p['vel'][i] + c1*r1*(p['pbest'][i]-p['pos'][i]) + c2*r2*(gbest_pos[i]-p['pos'][i])
                p['pos'][i] += p['vel'][i]
                p['pos'][i] = max(min_x, min(max_x, p['pos'][i]))
            val = objective_function(p['pos'])
            if val < p['pbest_val']:
                p['pbest'] = p['pos'][:]
                p['pbest_val'] = val
        best_particle = min(particles, key=lambda p: p['pbest_val'])
        if best_particle['pbest_val'] < gbest_val:
            gbest_pos = best_particle['pbest'][:]
            gbest_val = best_particle['pbest_val']
        history.append([p['pos'][:] for p in particles])
        if callback:
            callback(it, particles, gbest_pos, gbest_val)
    return gbest_pos, gbest_val, history

# pso velocity limit
def pso_velocity_limit(particles, iterations, w, c1, c2, vmax, min_x, max_x, callback=None):
    gbest = min(particles, key=lambda p: p['pbest_val'])
    gbest_pos = gbest['pbest'][:]
    gbest_val = gbest['pbest_val']

    history = []

    for it in range(iterations):
        for p in particles:
            for i in range(n):
                r1, r2 = random.random(), random.random()
                p['vel'][i] = w*p['vel'][i] + c1*r1*(p['pbest'][i]-p['pos'][i]) + c2*r2*(gbest_pos[i]-p['pos'][i])
                
                p['vel'][i] = max(-vmax, min(vmax, p['vel'][i]))
                p['pos'][i] += p['vel'][i]
                p['pos'][i] = max(min_x, min(max_x, p['pos'][i]))
            val = objective_function(p['pos'])
            if val < p['pbest_val']:
                p['pbest'] = p['pos'][:]
                p['pbest_val'] = val
        best_particle = min(particles, key=lambda p: p['pbest_val'])
        if best_particle['pbest_val'] < gbest_val:
            gbest_pos = best_particle['pbest'][:]
            gbest_val = best_particle['pbest_val']
        history.append([p['pos'][:] for p in particles])
        if callback:
            callback(it, particles, gbest_pos, gbest_val)
    return gbest_pos, gbest_val, history

# интерфейс
class PSO_GUI:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("Particle Swarm Optimization")
        self.root.geometry("900x700")
        self.min_x = -5
        self.max_x = 5
        self.create_widgets()
        self.root.mainloop()

    def create_widgets(self):
        frame = tk.Frame(self.root, padx=10, pady=10)
        frame.pack(fill="both", expand=True)

        labels = ["Количество итераций", "Скорость w", "Коэф. личного лучшего c1", "Коэф. глобального лучшего c2", "Количество частиц"]
        defaults = ["50", "0.5", "1.5", "1.5", "30"]

        self.entries = []
        for i,(text,default) in enumerate(zip(labels,defaults)):
            tk.Label(frame, text=text).grid(row=i,column=0,sticky="w",padx=5,pady=5)
            e = tk.Entry(frame)
            e.grid(row=i,column=1,pady=5)
            e.insert(0, default)
            self.entries.append(e)

        tk.Button(frame,text="Начать расчет",command=self.run_pso).grid(row=len(labels),column=0,columnspan=2,pady=10)

        
        self.result_text = tk.Text(frame,width=50,height=8)
        self.result_text.grid(row=6,column=0,columnspan=2,pady=10)

    def run_pso(self):
        try:
            iterations = int(self.entries[0].get())
            w = float(self.entries[1].get())
            c1 = float(self.entries[2].get())
            c2 = float(self.entries[3].get())
            pop_size = int(self.entries[4].get())
        except ValueError:
            messagebox.showerror("Ошибка","Некорректный ввод")
            return

        vmax = 0.5
        min_x = self.min_x
        max_x = self.max_x

        
        particles_classic = create_particles(pop_size,n,min_x,max_x)
        particles_limit = create_particles(pop_size,n,min_x,max_x)

        fig, ax = plt.subplots(figsize=(6,6))
        plt.ion()
        scatter = ax.scatter([],[])
        ax.set_xlim(min_x-1,max_x+1)
        ax.set_ylim(min_x-1,max_x+1)
        ax.set_title("Динамика частиц PSO")
        ax.set_xlabel("x1")
        ax.set_ylabel("x2")

       
        def update_plot(it, particles, gbest_pos, gbest_val):
            x = [p['pos'][0] for p in particles]
            y = [p['pos'][1] for p in particles]
            scatter.set_offsets(np.c_[x,y])
            ax.set_title(f"Итерация {it+1}, лучшее значение={gbest_val:.4f}")
            plt.pause(0.01)

        
        gbest_classic, val_classic, history_classic = pso_classic(particles_classic, iterations, w, c1, c2, min_x, max_x, callback=update_plot)

        
        scatter.remove()
        ax.cla()
        scatter = ax.scatter([],[])
        ax.set_xlim(min_x-1,max_x+1)
        ax.set_ylim(min_x-1,max_x+1)
        ax.set_title("Динамика частиц PSO с ограничением скорости")
        ax.set_xlabel("x1")
        ax.set_ylabel("x2")
        plt.draw()

        
        gbest_limit, val_limit, history_limit = pso_velocity_limit(particles_limit, iterations, w, c1, c2, vmax, min_x, max_x, callback=update_plot)

        plt.figure(figsize=(6,6))
        final_positions = history_classic[-1]
        x = [p[0] for p in final_positions]
        y = [p[1] for p in final_positions]
        plt.scatter(x, y, color='blue', label='Частицы')
        plt.scatter([gbest_classic[0]], [gbest_classic[1]], color='red', s=100, label='Лучшее решение')
        plt.title("Итоговый график PSO классический")
        plt.xlabel("x1")
        plt.ylabel("x2")
        plt.legend()
        plt.grid(True)

        plt.figure(figsize=(6,6))
        final_positions = history_limit[-1]
        x = [p[0] for p in final_positions]
        y = [p[1] for p in final_positions]
        plt.scatter(x, y, color='green', label='Частицы')
        plt.scatter([gbest_limit[0]], [gbest_limit[1]], color='red', s=100, label='Лучшее решение')
        plt.title("Итоговый график PSO с ограничением скорости")
        plt.xlabel("x1")
        plt.ylabel("x2")
        plt.legend()
        plt.grid(True)

        plt.show()

        plt.ioff()
        plt.show()

        
        self.result_text.delete("1.0", tk.END)
        self.result_text.insert(tk.END, "Лучшие решения:\n\n")
        self.result_text.insert(tk.END, f"PSO классический: x1={gbest_classic[0]:.4f}, x2={gbest_classic[1]:.4f}, значение={val_classic:.4f}\n")
        self.result_text.insert(tk.END, f"PSO с ограничением скорости: x1={gbest_limit[0]:.4f}, x2={gbest_limit[1]:.4f}, значение={val_limit:.4f}\n")


PSO_GUI()