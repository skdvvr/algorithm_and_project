import random
import numpy as np
import matplotlib.pyplot as plt

# ===============================
# Параметры задачи
# ===============================

n = 2
min_x = -5
max_x = 5

runs = 30
bits = 8

# базовые параметры
BASE_POP = 30
BASE_ITER = 50
BASE_MUT_PROB = 0.2
BASE_MUT_RATE = 0.1

# ===============================
# Целевая функция
# ===============================

def objective_function(x):
    return 0.5 * sum([xi**4 -16*xi**2 +5*xi for xi in x])

# ===============================
# REAL GA UTILS
# ===============================

def create_population(pop_size):
    return [[random.uniform(min_x,max_x) for _ in range(n)] for _ in range(pop_size)]

def crossover(p1,p2):
    return [(a+b)/2 for a,b in zip(p1,p2)]

def mutation(point,rate):

    for i in range(len(point)):

        if random.random() < rate:
            point[i]+=random.uniform(-1,1)
            point[i]=max(min_x,min(max_x,point[i]))

    return point

def roulette_selection(pop):

    fitness=[1/(1+objective_function(p)) for p in pop]

    s=sum(fitness)
    r=random.uniform(0,s)

    acc=0

    for p,f in zip(pop,fitness):
        acc+=f
        if acc>=r:
            return p

    return pop[-1]

# ===============================
# REAL GA CLASSIC
# ===============================

def ga_real_classic(pop,iterations,mut_prob,mut_rate):

    best=min(pop,key=objective_function)
    best_val=objective_function(best)

    history=[]

    for _ in range(iterations):

        new=[]

        while len(new)<len(pop):

            p1=random.choice(pop)
            p2=random.choice(pop)

            child=crossover(p1,p2)

            if random.random()<mut_prob:
                child=mutation(child,mut_rate)

            new.append(child)

        pop=new

        cur=min(pop,key=objective_function)
        val=objective_function(cur)

        if val<best_val:
            best_val=val

        history.append(best_val)

    return best_val,history

# ===============================
# REAL GA MODIFIED
# ===============================

def ga_real_parent_mod(pop,iterations,mut_prob,mut_rate):

    best=min(pop,key=objective_function)
    best_val=objective_function(best)

    history=[]

    for _ in range(iterations):

        new=[]

        while len(new)<len(pop):

            p1=roulette_selection(pop)
            p2=roulette_selection(pop)

            child=crossover(p1,p2)

            if random.random()<mut_prob:
                child=mutation(child,mut_rate)

            new.append(child)

        pop=new

        cur=min(pop,key=objective_function)
        val=objective_function(cur)

        if val<best_val:
            best_val=val

        history.append(best_val)

    return best_val,history

# ===============================
# BINARY UTILS
# ===============================

def create_binary_population(pop_size):
    return [[''.join(random.choice("01") for _ in range(bits)) for _ in range(n)]
            for _ in range(pop_size)]

def binary_to_real(point):

    res=[]

    for b in point:

        d=int(b,2)
        m=2**len(b)-1

        res.append(min_x+(d/m)*(max_x-min_x))

    return res

def binary_mutation(point,rate):

    new=[]

    for bits_str in point:

        b=list(bits_str)

        for i in range(len(b)):

            if random.random()<rate:
                b[i]='1' if b[i]=='0' else '0'

        new.append(''.join(b))

    return new

def binary_crossover(p1,p2):

    child=[]

    for a,b in zip(p1,p2):

        pt=random.randint(1,len(a)-1)

        child.append(a[:pt]+b[pt:])

    return child

# ===============================
# BINARY GA CLASSIC
# ===============================

def ga_binary_classic(pop,iterations,mut_prob,mut_rate):

    best_val=objective_function(binary_to_real(pop[0]))

    history=[]

    for _ in range(iterations):

        new=[]

        while len(new)<len(pop):

            p1=random.choice(pop)
            p2=random.choice(pop)

            child=binary_crossover(p1,p2)

            if random.random()<mut_prob:
                child=binary_mutation(child,mut_rate)

            new.append(child)

        pop=new

        cur=min(pop,key=lambda p:objective_function(binary_to_real(p)))
        val=objective_function(binary_to_real(cur))

        if val<best_val:
            best_val=val

        history.append(best_val)

    return best_val,history

# ===============================
# BINARY GA MODIFIED
# ===============================

def ga_binary_parent_mod(pop,iterations,mut_prob,mut_rate):

    best_val=objective_function(binary_to_real(pop[0]))

    history=[]

    for _ in range(iterations):

        new=[]

        while len(new)<len(pop):

            p1=random.choice(pop)
            p2=random.choice(pop)

            child=binary_crossover(p1,p2)

            if random.random()<mut_prob:
                child=binary_mutation(child,mut_rate)

            new.append(child)

        pop=new

        cur=min(pop,key=lambda p:objective_function(binary_to_real(p)))
        val=objective_function(binary_to_real(cur))

        if val<best_val:
            best_val=val

        history.append(best_val)

    return best_val,history

# ===============================
# МНОГОКРАТНЫЕ ЗАПУСКИ
# ===============================

def run_experiment(algorithm,pop_generator,pop_size,iterations,mut_prob,mut_rate):

    results=[]

    for _ in range(runs):

        pop=pop_generator(pop_size)

        val,_=algorithm(pop,iterations,mut_prob,mut_rate)

        results.append(val)

    return np.min(results),np.mean(results),np.std(results)

def convergence_study(algorithm, pop_generator, pop_size, iterations, mut_prob, mut_rate):

    histories = []

    for _ in range(runs):

        pop = pop_generator(pop_size)

        _, history = algorithm(pop, iterations, mut_prob, mut_rate)

        histories.append(history)

    avg_history = np.mean(histories, axis=0)

    return avg_history

# ===============================
# ИССЛЕДОВАНИЕ ПАРАМЕТРОВ
# ===============================

algorithms={
"GA_real_classic":(ga_real_classic,create_population),
"GA_real_parent_mod":(ga_real_parent_mod,create_population),
"GA_binary_classic":(ga_binary_classic,create_binary_population),
"GA_binary_parent_mod":(ga_binary_parent_mod,create_binary_population)
}

population_values=[10,20,50,100]
mutation_prob_values=[0.05,0.1,0.2,0.3]
mutation_rate_values=[0.01,0.05,0.1,0.2]
iteration_values=[20,50,100,200]

if __name__ == "__main__":

    for name,(algo,pop_gen) in algorithms.items():

        print("\n================================")
        print("Algorithm:",name)
        print("================================")

        # POPULATION SIZE
        print("\nPopulation size study")
        print("Pop | Best | Mean | Std")

        for p in population_values:

            b,m,s=run_experiment(algo,pop_gen,p,BASE_ITER,BASE_MUT_PROB,BASE_MUT_RATE)

            print(f"{p:4} | {b:6.3f} | {m:6.3f} | {s:6.3f}")

        # MUTATION PROB
        print("\nMutation probability study")
        print("Prob | Best | Mean | Std")

        for mp in mutation_prob_values:

            b,m,s=run_experiment(algo,pop_gen,BASE_POP,BASE_ITER,mp,BASE_MUT_RATE)

            print(f"{mp:4.2f} | {b:6.3f} | {m:6.3f} | {s:6.3f}")

        # MUTATION RATE
        print("\nMutation rate study")
        print("Rate | Best | Mean | Std")

        for mr in mutation_rate_values:

            b,m,s=run_experiment(algo,pop_gen,BASE_POP,BASE_ITER,BASE_MUT_PROB,mr)

            print(f"{mr:4.2f} | {b:6.3f} | {m:6.3f} | {s:6.3f}")

        # ITERATIONS
        print("\nIterations study")
        print("Iter | Best | Mean | Std")

        for it in iteration_values:

            b,m,s=run_experiment(algo,pop_gen,BASE_POP,it,BASE_MUT_PROB,BASE_MUT_RATE)

            print(f"{it:4} | {b:6.3f} | {m:6.3f} | {s:6.3f}")

# ===============================
# ГРАФИКИ СХОДИМОСТИ
# ===============================

if __name__ == "__main__":

    for name,(algo,pop_gen) in algorithms.items():

        avg_history = convergence_study(
            algo,
            pop_gen,
            BASE_POP,
            BASE_ITER,
            BASE_MUT_PROB,
            BASE_MUT_RATE
        )

        plt.figure(figsize=(7,5))

        plt.plot(avg_history)

        plt.title(f"Convergence: {name}")
        plt.xlabel("Iteration")
        plt.ylabel("Best value")

        plt.grid()

    plt.show()