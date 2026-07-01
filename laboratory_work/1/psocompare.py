import random
import numpy as np
import matplotlib.pyplot as plt

# ===============================
# ПАРАМЕТРЫ
# ===============================

n = 2
min_x = -5
max_x = 5

runs = 30

BASE_POP = 30
BASE_ITER = 50
BASE_W = 0.5
BASE_C1 = 1.5
BASE_C2 = 1.5
BASE_VMAX = 0.5

# ===============================
# ЦЕЛЕВАЯ ФУНКЦИЯ
# ===============================

def objective_function(x):
    return 0.5 * sum([xi**4 - 16*xi**2 + 5*xi for xi in x])

# ===============================
# СОЗДАНИЕ ЧАСТИЦ
# ===============================

def create_particles(pop_size):

    particles = []

    for _ in range(pop_size):

        pos = [random.uniform(min_x, max_x) for _ in range(n)]
        vel = [random.uniform(-1, 1) for _ in range(n)]

        particles.append({
            "pos": pos,
            "vel": vel,
            "pbest": pos[:],
            "pbest_val": objective_function(pos)
        })

    return particles

# ===============================
# PSO CLASSIC
# ===============================

def pso_classic(particles, iterations, w, c1, c2):

    gbest = min(particles, key=lambda p: p["pbest_val"])
    gbest_pos = gbest["pbest"][:]
    gbest_val = gbest["pbest_val"]

    history = []

    for _ in range(iterations):

        for p in particles:

            for i in range(n):

                r1 = random.random()
                r2 = random.random()

                p["vel"][i] = (
                    w * p["vel"][i]
                    + c1 * r1 * (p["pbest"][i] - p["pos"][i])
                    + c2 * r2 * (gbest_pos[i] - p["pos"][i])
                )

                p["pos"][i] += p["vel"][i]
                p["pos"][i] = max(min_x, min(max_x, p["pos"][i]))

            val = objective_function(p["pos"])

            if val < p["pbest_val"]:
                p["pbest"] = p["pos"][:]
                p["pbest_val"] = val

        best = min(particles, key=lambda p: p["pbest_val"])

        if best["pbest_val"] < gbest_val:
            gbest_pos = best["pbest"][:]
            gbest_val = best["pbest_val"]

        history.append(gbest_val)

    return gbest_val, history

# ===============================
# PSO С ОГРАНИЧЕНИЕМ СКОРОСТИ
# ===============================

def pso_velocity_limit(particles, iterations, w, c1, c2, vmax):

    gbest = min(particles, key=lambda p: p["pbest_val"])
    gbest_pos = gbest["pbest"][:]
    gbest_val = gbest["pbest_val"]

    history = []

    for _ in range(iterations):

        for p in particles:

            for i in range(n):

                r1 = random.random()
                r2 = random.random()

                p["vel"][i] = (
                    w * p["vel"][i]
                    + c1 * r1 * (p["pbest"][i] - p["pos"][i])
                    + c2 * r2 * (gbest_pos[i] - p["pos"][i])
                )

                p["vel"][i] = max(-vmax, min(vmax, p["vel"][i]))

                p["pos"][i] += p["vel"][i]
                p["pos"][i] = max(min_x, min(max_x, p["pos"][i]))

            val = objective_function(p["pos"])

            if val < p["pbest_val"]:
                p["pbest"] = p["pos"][:]
                p["pbest_val"] = val

        best = min(particles, key=lambda p: p["pbest_val"])

        if best["pbest_val"] < gbest_val:
            gbest_pos = best["pbest"][:]
            gbest_val = best["pbest_val"]

        history.append(gbest_val)

    return gbest_val, history

# ===============================
# МНОГОКРАТНЫЕ ЗАПУСКИ
# ===============================

def run_experiment(algorithm, pop_size, iterations, w, c1, c2, vmax=None):

    results = []

    for _ in range(runs):

        particles = create_particles(pop_size)

        if vmax is None:
            val, _ = algorithm(particles, iterations, w, c1, c2)
        else:
            val, _ = algorithm(particles, iterations, w, c1, c2, vmax)

        results.append(val)

    return np.min(results), np.mean(results), np.std(results)

# ===============================
# СХОДИМОСТЬ
# ===============================

def convergence_study(algorithm, pop_size, iterations, w, c1, c2, vmax=None):

    histories = []

    for _ in range(runs):

        particles = create_particles(pop_size)

        if vmax is None:
            _, history = algorithm(particles, iterations, w, c1, c2)
        else:
            _, history = algorithm(particles, iterations, w, c1, c2, vmax)

        histories.append(history)

    return np.mean(histories, axis=0)

# ===============================
# ПАРАМЕТРЫ ДЛЯ ИССЛЕДОВАНИЯ
# ===============================

population_values = [10, 20, 50, 100]
w_values = [0.2, 0.4, 0.6, 0.8]
c_values = [0.5, 1.0, 1.5, 2.0]
iteration_values = [20, 50, 100, 200]
vmax_values = [0.1, 0.3, 0.5, 1.0]

algorithms = {
    "PSO_classic": (pso_classic, None),
    "PSO_velocity_limit": (pso_velocity_limit, BASE_VMAX)
}

# ===============================
# ИССЛЕДОВАНИЕ
# ===============================
if __name__ == "__main__":
    for name, (algo, vmax) in algorithms.items():

        print("\n============================")
        print("Algorithm:", name)
        print("============================")

        print("\nPopulation size study")
        print("Pop | Best | Mean | Std")

        for p in population_values:
            b, m, s = run_experiment(algo, p, BASE_ITER, BASE_W, BASE_C1, BASE_C2, vmax)
            print(f"{p:4} | {b:6.3f} | {m:6.3f} | {s:6.3f}")

        print("\nInertia weight study")
        print("w | Best | Mean | Std")

        for w in w_values:
            b, m, s = run_experiment(algo, BASE_POP, BASE_ITER, w, BASE_C1, BASE_C2, vmax)
            print(f"{w:4.2f} | {b:6.3f} | {m:6.3f} | {s:6.3f}")

        print("\nAcceleration coefficients study")
        print("c | Best | Mean | Std")

        for c in c_values:
            b, m, s = run_experiment(algo, BASE_POP, BASE_ITER, BASE_W, c, c, vmax)
            print(f"{c:4.2f} | {b:6.3f} | {m:6.3f} | {s:6.3f}")

        print("\nIterations study")
        print("Iter | Best | Mean | Std")

        for it in iteration_values:
            b, m, s = run_experiment(algo, BASE_POP, it, BASE_W, BASE_C1, BASE_C2, vmax)
            print(f"{it:4} | {b:6.3f} | {m:6.3f} | {s:6.3f}")

        # исследование vmax только для модифицированного PSO
        if name == "PSO_velocity_limit":

            print("\nVelocity limit study")
            print("vmax | Best | Mean | Std")

            for v in vmax_values:
                b, m, s = run_experiment(algo, BASE_POP, BASE_ITER, BASE_W, BASE_C1, BASE_C2, v)
                print(f"{v:4.2f} | {b:6.3f} | {m:6.3f} | {s:6.3f}")

# ===============================
# ГРАФИКИ СХОДИМОСТИ
# ===============================

if __name__ == "__main__":
    for name, (algo, vmax) in algorithms.items():

        avg_history = convergence_study(
            algo,
            BASE_POP,
            BASE_ITER,
            BASE_W,
            BASE_C1,
            BASE_C2,
            vmax
        )

        plt.figure(figsize=(7,5))
        plt.plot(avg_history)
        plt.title(f"Convergence: {name}")
        plt.xlabel("Iteration")
        plt.ylabel("Best value")
        plt.grid()

    plt.show()