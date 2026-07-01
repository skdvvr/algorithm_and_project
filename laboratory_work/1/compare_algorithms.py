import time
import numpy as np
import pandas as pd

from psocompare import (
    create_particles,
    pso_classic,
    pso_velocity_limit
)

from gacompare import (
    create_population,
    create_binary_population,
    ga_real_classic,
    ga_real_parent_mod,
    ga_binary_classic,
    ga_binary_parent_mod
)

runs = 30

# ===============================
# ФИКСИРОВАННЫЕ ПАРАМЕТРЫ
# ===============================

CONFIGS = {
    "PSO_classic": lambda: pso_classic(
        create_particles(100), 100, 0.2, 1.5, 1.5
    ),

    "PSO_velocity_limit": lambda: pso_velocity_limit(
        create_particles(100), 100, 0.5, 0.5, 0.5, 0.1
    ),

    "GA_real_classic": lambda: ga_real_classic(
        create_population(100), 500, 0.20, 0.20
    ),

    "GA_real_parent_mod": lambda: ga_real_parent_mod(
        create_population(100), 500, 0.10, 0.20
    ),

    "GA_binary_classic": lambda: ga_binary_classic(
        create_binary_population(100), 500, 0.30, 0.20
    ),

    "GA_binary_parent_mod": lambda: ga_binary_parent_mod(
        create_binary_population(100), 500, 0.30, 0.20
    )
}

# ===============================
# ШАГ 1: НАЙТИ GLOBAL BEST
# ===============================

def find_global_best():

    all_results = []

    for name, func in CONFIGS.items():
        print(f"Scanning {name}...")

        for _ in range(runs):
            val, _ = func()
            all_results.append(val)

    return min(all_results)

# ===============================
# ШАГ 2: АНАЛИЗ ПО THRESHOLD
# ===============================

def analyze_algorithm(func, threshold):

    iters = []
    times = []
    success = 0

    for _ in range(runs):

        start_time = time.time()

        best_val, history = func()

        found = False

        for i, val in enumerate(history):

            if val <= threshold:
                elapsed = time.time() - start_time

                iters.append(i + 1)
                times.append(elapsed)
                success += 1
                found = True
                break

        # если не достиг
        if not found:
            iters.append(len(history))
            times.append(time.time() - start_time)

    return {
        "Iter_mean": np.mean(iters),
        "Time_mean": np.mean(times),
        "Success_rate": success / runs
    }

# ===============================
# MAIN
# ===============================

def main():

    print("Finding global best...\n")

    global_best = find_global_best()

    epsilon = 1e-1
    threshold = global_best + epsilon

    print(f"\nGlobal best: {global_best:.6f}")
    print(f"Threshold: {threshold:.6f}\n")

    results = {}

    for name, func in CONFIGS.items():

        print(f"Analyzing {name}...")

        res = analyze_algorithm(func, threshold)
        results[name] = res

    df = pd.DataFrame(results).T

    print("\n=========== CORRECT COMPARISON ===========\n")
    print(df.round(4))

    df.to_csv("comparison_correct.csv")

# ===============================

if __name__ == "__main__":
    main()