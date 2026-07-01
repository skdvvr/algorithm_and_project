import random
import tkinter as tk
from tkinter import ttk, messagebox
import matplotlib.pyplot as plt
import numpy as np

n = 2  


def objective_function(x):
    return 0.5 * sum([xi**4 -16*xi**2 +5*xi for xi in x])

# ga utils
def create_random_point(n, min_x, max_x):
    return [random.uniform(min_x, max_x) for _ in range(n)]

def create_population(pop_size, n, min_x, max_x):
    return [create_random_point(n, min_x, max_x) for _ in range(pop_size)]

def crossover(parent1, parent2):
    return [random.random()*p1 + (1-random.random())*p2 for p1,p2 in zip(parent1,parent2)]

def mutation(point, rate, min_x, max_x):
    for i in range(len(point)):
        if random.random() < rate:
            point[i] += random.uniform(-1,1)
            point[i] = max(min_x, min(max_x, point[i]))
    return point

def roulette_selection(population):
    fitness = [1/(1+objective_function(p)) for p in population]
    s = sum(fitness)
    r = random.uniform(0,s)
    acc = 0
    for p,f in zip(population, fitness):
        acc += f
        if acc >= r:
            return p
    return population[-1]

# GA 
def ga_real_classic(population, iterations, mutation_probability, mutation_rate, min_x, max_x):
    best = min(population, key=objective_function)
    best_val = objective_function(best)
    pop_size = len(population)
    history=[]
    for it in range(iterations):
        new_population=[]
        while len(new_population)<pop_size:
            p1=random.choice(population)
            p2=random.choice(population)
            child=crossover(p1,p2)
            if random.random()<mutation_probability:
                child=mutation(child,mutation_rate,min_x,max_x)
            new_population.append(child)
        population=new_population
        current=min(population,key=objective_function)
        val=objective_function(current)
        if val<best_val:
            best=current
            best_val=val
        history.append((it,population.copy(),best.copy(),best_val))
    return best,best_val,history

# ga modified 
def ga_real_parent_mod(population, iterations, mutation_probability, mutation_rate, min_x, max_x):
    best = min(population, key=objective_function)
    best_val = objective_function(best)
    pop_size = len(population)
    history=[]
    for it in range(iterations):
        new_population=[]
        while len(new_population)<pop_size:
            p1=roulette_selection(population)
            p2=roulette_selection(population)
            child=crossover(p1,p2)
            if random.random()<mutation_probability:
                child=mutation(child,mutation_rate,min_x,max_x)
            new_population.append(child)
        population=new_population
        current=min(population,key=objective_function)
        val=objective_function(current)
        if val<best_val:
            best=current
            best_val=val
        history.append((it,population.copy(),best.copy(),best_val))
    return best,best_val,history

# binary ga
def create_random_binary_point(n, bits_per_var):
    return [''.join(random.choice('01') for _ in range(bits_per_var)) for _ in range(n)]

def create_binary_population(pop_size, n, bits_per_var):
    return [create_random_binary_point(n, bits_per_var) for _ in range(pop_size)]

def binary_to_real(point, min_x, max_x):
    real_point=[]
    for bits in point:
        decimal=int(bits,2)
        max_decimal=2**len(bits)-1
        real_point.append(min_x+(decimal/max_decimal)*(max_x-min_x))
    return real_point

def binary_mutation(point, rate):
    new_point=[]
    for bits in point:
        new_bits=''.join('1' if b=='0' else '0' if random.random()<rate else b for b in bits)
        new_point.append(new_bits)
    return new_point

def binary_crossover(parent1,parent2):
    child=[]
    for b1,b2 in zip(parent1,parent2):
        point=random.randint(1,len(b1)-1)
        child.append(b1[:point]+b2[point:])
    return child

def roulette_selection_binary(population, min_x, max_x):
    fitness=[1/(1+objective_function(binary_to_real(p,min_x,max_x))) for p in population]
    s=sum(fitness)
    r=random.uniform(0,s)
    acc=0
    for p,f in zip(population,fitness):
        acc+=f
        if acc>=r:
            return p
    return population[-1]

def ga_binary_classic(population, iterations, mutation_probability, mutation_rate, min_x, max_x):
    best = min(population, key=lambda p: objective_function(binary_to_real(p,min_x,max_x)))
    best_val = objective_function(binary_to_real(best,min_x,max_x))
    pop_size=len(population)
    history=[]
    for it in range(iterations):
        new_population=[]
        while len(new_population)<pop_size:
            p1=random.choice(population)
            p2=random.choice(population)
            child=binary_crossover(p1,p2)
            if random.random()<mutation_probability:
                child=binary_mutation(child,mutation_rate)
            new_population.append(child)
        population=new_population
        current=min(population,key=lambda p: objective_function(binary_to_real(p,min_x,max_x)))
        val=objective_function(binary_to_real(current,min_x,max_x))
        if val<best_val:
            best=current
            best_val=val
        history.append((it,population.copy(),best.copy(),best_val))
    return best,best_val,history
#ga binary modified
def ga_binary_parent_mod(population, iterations, mutation_probability, mutation_rate, min_x, max_x):
    best = min(population, key=lambda p: objective_function(binary_to_real(p,min_x,max_x)))
    best_val = objective_function(binary_to_real(best,min_x,max_x))
    pop_size=len(population)
    history=[]
    for it in range(iterations):
        new_population=[]
        while len(new_population)<pop_size:
            p1=roulette_selection_binary(population,min_x,max_x)
            p2=roulette_selection_binary(population,min_x,max_x)
            child=binary_crossover(p1,p2)
            if random.random()<mutation_probability:
                child=binary_mutation(child,mutation_rate)
            new_population.append(child)
        population=new_population
        current=min(population,key=lambda p: objective_function(binary_to_real(p,min_x,max_x)))
        val=objective_function(binary_to_real(current,min_x,max_x))
        if val<best_val:
            best=current
            best_val=val
        history.append((it,population.copy(),best.copy(),best_val))
    return best,best_val,history

#интерфейс
class GA_GUI:
    def __init__(self):
        self.root=tk.Tk()
        self.root.title("Genetic Algorithms")
        self.root.geometry("1000x700")
        self.create_widgets()
        self.root.mainloop()

    def create_widgets(self):
        frame=tk.Frame(self.root,padx=10,pady=10)
        frame.pack(fill="both",expand=True)

        labels=["Количество поколений","Размер популяции","Мин значение гена",
                "Макс значение гена","Вероятность мутации","Скорость мутации"]
        defaults=["50","20","-5","5","0.2","0.1"]

        self.entries=[]
        for i,(text,default) in enumerate(zip(labels,defaults)):
            tk.Label(frame,text=text).grid(row=i,column=0,sticky="w",padx=5,pady=5)
            e=tk.Entry(frame)
            e.grid(row=i,column=1,pady=5)
            e.insert(0,default)
            self.entries.append(e)

        tk.Button(frame,text="Начать расчет",command=self.run_ga).grid(row=len(labels),column=0,columnspan=2,pady=10)

        
        self.tree=ttk.Treeview(frame,columns=("№","Значение","Ген1","Ген2"),show="headings",height=10)
        for col in self.tree["columns"]:
            self.tree.heading(col,text=col)
            self.tree.column(col,width=80)
        self.tree.grid(row=0,column=2,rowspan=7,padx=20)
        
        self.result_text = tk.Text(frame, width=50, height=8)
        self.result_text.grid(row=7, column=0, columnspan=3, pady=10)

    def run_ga(self):
        try:
            iterations=int(self.entries[0].get())
            pop_size=int(self.entries[1].get())
            min_x=float(self.entries[2].get())
            max_x=float(self.entries[3].get())
            mutation_probability=float(self.entries[4].get())
            mutation_rate=float(self.entries[5].get())
        except ValueError:
            messagebox.showerror("Ошибка","Некорректный ввод")
            return

        algorithms={
            "GA_real_classic": lambda: ga_real_classic(create_population(pop_size,n,min_x,max_x),
                                                      iterations,mutation_probability,mutation_rate,min_x,max_x),
            "GA_real_parent_mod": lambda: ga_real_parent_mod(create_population(pop_size,n,min_x,max_x),
                                                            iterations,mutation_probability,mutation_rate,min_x,max_x),
            "GA_binary_classic": lambda: ga_binary_classic(create_binary_population(pop_size,n,8),
                                                           iterations,mutation_probability,mutation_rate,min_x,max_x),
            "GA_binary_parent_mod": lambda: ga_binary_parent_mod(create_binary_population(pop_size,n,8),
                                                                iterations,mutation_probability,mutation_rate,min_x,max_x)
        }

        fig,axs=plt.subplots(2,2,figsize=(12,10))
        plt.ion()
        best_points={}
        for ax,(name,func) in zip(axs.flatten(),algorithms.items()):
            best,best_val,history=func()
            
            if isinstance(best[0], str):
                best_real=binary_to_real(best,min_x,max_x)
            else:
                best_real=best
            best_points[name]=best_real

            x_vals=np.linspace(min_x,max_x,200)
            y_curve=0.5*(x_vals**4-16*x_vals**2+5*x_vals + best_real[1]**4-16*best_real[1]**2+5*best_real[1])
            ax.plot(x_vals,y_curve)
            ax.scatter(best_real[0],objective_function(best_real),color='red',s=80,label="Best")
            ax.set_title(name)
            ax.legend()

            
            self.tree.delete(*self.tree.get_children())
            for idx,p in enumerate(history[-1][1],1):
                if isinstance(p[0], str):
                    real=binary_to_real(p,min_x,max_x)
                    self.tree.insert("",tk.END,values=(idx,round(objective_function(real),3),round(real[0],3),round(real[1],3)))
                else:
                    self.tree.insert("",tk.END,values=(idx,round(objective_function(p),3),round(p[0],3),round(p[1],3)))
            self.root.update()

        plt.tight_layout()
        plt.ioff()
        plt.show()
        final_message = "Лучшие решения по алгоритмам:\n\n"
        for name, point in best_points.items():
            final_message += f"{name}: x1={point[0]:.4f}, x2={point[1]:.4f}, значение={objective_function(point):.4f}\n"

        
        self.result_text.delete("1.0", tk.END)
        self.result_text.insert(tk.END, "Лучшие решения по алгоритмам:\n\n")
        for name, point in best_points.items():
            self.result_text.insert(tk.END, f"{name}: x1={point[0]:.4f}, x2={point[1]:.4f}, значение={objective_function(point):.4f}\n")
        messagebox.showinfo("Итоговые результаты", final_message)
        for name,point in best_points.items():
            print(f"{name}: x1={point[0]:.4f}, x2={point[1]:.4f}, значение={objective_function(point):.4f}")


GA_GUI()