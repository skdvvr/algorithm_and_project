#!/usr/bin/env python3
# -*- coding: utf-8 -*-


from __future__ import annotations

import csv
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from solve_fixed import HamiltonianSolver, Puzzle15, SearchStats
except ImportError:
    # На случай если пользователь переименовал solve_fixed.py в solve.py.
    from solve import HamiltonianSolver, Puzzle15, SearchStats  # type: ignore


Cell = Tuple[int, int]
State = Tuple[int, ...]


HAMILTONIAN_ALGORITHMS = [
    "Backtracking",
    "Backtracking + Warnsdorff",
    "Backtracking + Connectivity",
    "Backtracking + Backjumping",
]

PUZZLE_ALGORITHMS = [
    "Greedy Manhattan",
    "BFS",
    "IDA*",
    "Backjumping DFS",
]

# Единая цветовая схема для всех графиков.
# Один и тот же алгоритм всегда рисуется одним и тем же цветом.
ALGORITHM_COLORS = {
    # Гамильтонов путь
    "Backtracking": "#4E79A7",
    "Backtracking + Warnsdorff": "#F28E2B",
    "Backtracking + Connectivity": "#59A14F",
    "Backtracking + Backjumping": "#E15759",

    # Пятнашки
    "Greedy Manhattan": "#B07AA1",
    "BFS": "#76B7B2",
    "IDA*": "#EDC948",
    "Backjumping DFS": "#9C755F",
}

DEFAULT_BAR_COLOR = "#BAB0AC"


# ============================================================
# Общие функции
# ============================================================

def safe_filename(text: str) -> str:
    return (
        text.replace(" ", "_")
        .replace("/", "_")
        .replace("\\", "_")
        .replace("+", "plus")
        .replace("*", "star")
        .replace(":", "_")
        .replace("=", "_")
    )


def save_csv(rows: List[Dict[str, object]], filename: Path) -> None:
    if not rows:
        return
    with open(filename, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def validate_stats(stats: SearchStats) -> str:
    """Проверка главного инварианта счётчиков."""
    return "yes" if stats.generated >= stats.expanded else "NO: generated < expanded"


def stats_to_row(
    *,
    task: str,
    instance: str,
    algorithm: str,
    stats: SearchStats,
    protocol_limit: str,
    repeat: int,
    search_mode: str,
    best_length: Optional[int],
    instance_details: str,
) -> Dict[str, object]:
    elapsed = max(stats.elapsed, 1e-12)

    quality_gap: object = ""
    if stats.found and best_length is not None and stats.solution_length > 0:
        quality_gap = stats.solution_length - best_length

    return {
        "task": task,
        "instance": instance,
        "instance_details": instance_details,
        "repeat": repeat,
        "algorithm": algorithm,
        "search_mode": search_mode,
        "found": int(stats.found),
        "completed": int(stats.completed),
        "total_solutions": stats.total_solutions,
        "solution_length": stats.solution_length,
        "elapsed_sec": round(stats.elapsed, 6),
        "generated": stats.generated,
        "expanded": stats.expanded,
        "pruned": stats.pruned,
        "max_frontier": stats.max_frontier,
        "max_depth": stats.max_depth,
        "nodes_per_sec": round(stats.expanded / elapsed, 2),
        "quality_gap": quality_gap,
        "generated_ge_expanded": validate_stats(stats),
        "protocol_limit": protocol_limit,
        "notes": stats.notes.replace("\n", " | "),
    }


def print_table(rows: List[Dict[str, object]]) -> None:
    columns = [
        "task",
        "instance",
        "repeat",
        "algorithm",
        "search_mode",
        "found",
        "completed",
        "total_solutions",
        "solution_length",
        "elapsed_sec",
        "generated",
        "expanded",
        "pruned",
        "max_frontier",
        "max_depth",
        "quality_gap",
        "generated_ge_expanded",
        "protocol_limit",
    ]

    widths = {col: max(len(col), *(len(str(row[col])) for row in rows)) for col in columns}
    header = " | ".join(col.ljust(widths[col]) for col in columns)
    print(header)
    print("-" * len(header))
    for row in rows:
        print(" | ".join(str(row[col]).ljust(widths[col]) for col in columns))


def mean_number(group: List[Dict[str, object]], key: str) -> float:
    values = [float(row[key]) for row in group if row[key] != ""]
    return statistics.mean(values) if values else 0.0


def summarize(rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
    groups = defaultdict(list)
    for row in rows:
        groups[(row["task"], row["instance"], row["search_mode"], row["algorithm"])].append(row)

    summary: List[Dict[str, object]] = []
    for (task, instance, search_mode, algorithm), group in groups.items():
        found_rate = sum(int(row["found"]) for row in group) / len(group)
        completed_rate = sum(int(row["completed"]) for row in group) / len(group)
        bad_counter_rows = [row for row in group if row["generated_ge_expanded"] != "yes"]

        summary.append({
            "task": task,
            "instance": instance,
            "search_mode": search_mode,
            "algorithm": algorithm,
            "runs": len(group),
            "found_rate": round(found_rate, 3),
            "completed_rate": round(completed_rate, 3),
            "avg_total_solutions": round(mean_number(group, "total_solutions"), 2),
            "avg_solution_length": round(mean_number(group, "solution_length"), 2),
            "avg_elapsed_sec": round(mean_number(group, "elapsed_sec"), 6),
            "avg_generated": round(mean_number(group, "generated"), 2),
            "avg_expanded": round(mean_number(group, "expanded"), 2),
            "avg_pruned": round(mean_number(group, "pruned"), 2),
            "avg_max_frontier": round(mean_number(group, "max_frontier"), 2),
            "avg_max_depth": round(mean_number(group, "max_depth"), 2),
            "counter_check": "ok" if not bad_counter_rows else "ERROR",
        })

    return summary


def save_chart_for_instance(
    summary_rows: List[Dict[str, object]],
    *,
    task: str,
    instance: str,
    search_mode: str,
    metric: str,
    ylabel: str,
    title: str,
    output_dir: Path,
) -> Path:
    selected_rows = [
        row for row in summary_rows
        if row["task"] == task and row["instance"] == instance and row["search_mode"] == search_mode
    ]
    if not selected_rows:
        raise ValueError(f"Нет данных для графика: {task}, {instance}, {search_mode}, {metric}")

    # Сохраняем порядок алгоритмов, как в протоколе.
    order = HAMILTONIAN_ALGORITHMS if task == "hamiltonian_path" else PUZZLE_ALGORITHMS
    selected_rows.sort(key=lambda row: order.index(str(row["algorithm"])) if row["algorithm"] in order else 999)

    labels = [str(row["algorithm"]) for row in selected_rows]
    values = [float(row[metric]) for row in selected_rows]

    colors = [ALGORITHM_COLORS.get(label, DEFAULT_BAR_COLOR) for label in labels]

    plt.figure(figsize=(10, 5.5))
    plt.bar(labels, values, color=colors, edgecolor="black", linewidth=0.6)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.xticks(rotation=22, ha="right")
    plt.tight_layout()

    filename = output_dir / (
        f"{safe_filename(task)}__{safe_filename(instance)}__"
        f"{safe_filename(search_mode)}__{metric}.png"
    )
    plt.savefig(filename, dpi=200)
    plt.close()
    return filename


def save_all_charts(summary_rows: List[Dict[str, object]], output_dir: Path) -> List[Path]:
    chart_files: List[Path] = []
    groups = sorted({
        (str(row["task"]), str(row["instance"]), str(row["search_mode"]))
        for row in summary_rows
    })

    metrics = [
        ("avg_elapsed_sec", "Среднее время работы, сек", "Время работы"),
        ("avg_generated", "Среднее число сгенерированных состояний", "Сгенерированные состояния"),
        ("avg_expanded", "Среднее число раскрытых состояний", "Раскрытые состояния"),
        ("avg_pruned", "Среднее число отсечённых ветвей", "Отсечения"),
        ("avg_max_frontier", "Средний max_frontier", "Оценка памяти"),
        ("avg_total_solutions", "Среднее число найденных решений", "Найденные решения"),
    ]

    for task, instance, search_mode in groups:
        for metric, ylabel, title_start in metrics:
            chart_files.append(
                save_chart_for_instance(
                    summary_rows,
                    task=task,
                    instance=instance,
                    search_mode=search_mode,
                    metric=metric,
                    ylabel=ylabel,
                    title=f"{title_start}\n{task}, {instance}, режим: {search_mode}",
                    output_dir=output_dir,
                )
            )
    return chart_files


# ============================================================
# Исследование задачи 1: гамильтонов путь
# ============================================================

def run_hamiltonian_experiments() -> List[Dict[str, object]]:
    """Запускает исследование для прямоугольной сетки.

    Главное: основной режим для этой задачи — all_solutions, потому что в задании
    сказано породить все пути из старта в финиш. Для 7x7 полный перебор идёт
    с одинаковым лимитом времени, иначе он может работать слишком долго.
    """

    test_cases = [
        {
            "name": "4x4_exact_all",
            "rows": 4,
            "cols": 4,
            "start": (0, 0),
            "finish": (3, 2),
            "blocked": set(),
            "time_limit": None,
            "search_mode": "all_solutions",
            "stop_after_first": False,
            "repeats": 1,
        },
        {
            "name": "5x5_exact_all",
            "rows": 5,
            "cols": 5,
            "start": (0, 0),
            "finish": (0, 2),
            "blocked": set(),
            "time_limit": None,
            "search_mode": "all_solutions",
            "stop_after_first": False,
            "repeats": 1,
        },
        {
            "name": "7x7_protocol_all_180s",
            "rows": 7,
            "cols": 7,
            "start": (0, 0),
            "finish": (0, 2),
            "blocked": set(),
            "time_limit": 180.0,
            "search_mode": "all_solutions_time_limited",
            "stop_after_first": False,
            "repeats": 1,
        },
        {
            "name": "7x7_demo_first_180s",
            "rows": 7,
            "cols": 7,
            "start": (0, 0),
            "finish": (0, 2),
            "blocked": set(),
            "time_limit": 180.0,
            "search_mode": "first_solution_demo",
            "stop_after_first": True,
            "repeats": 1,
        },
    ]

    rows: List[Dict[str, object]] = []

    for case in test_cases:
        case_stats: List[Tuple[str, int, SearchStats, str]] = []
        details = (
            f"grid={case['rows']}x{case['cols']}; "
            f"start={case['start']}; finish={case['finish']}; "
            f"blocked={sorted(case['blocked'])}"
        )

        for repeat in range(1, int(case["repeats"]) + 1):
            for algorithm in HAMILTONIAN_ALGORITHMS:
                solver = HamiltonianSolver(
                    rows=int(case["rows"]),
                    cols=int(case["cols"]),
                    start=case["start"],
                    finish=case["finish"],
                    blocked=set(case["blocked"]),
                    time_limit=case["time_limit"],
                    randomize_moves=False,
                    seed=42,
                )

                _, stats = solver.solve_all(
                    algorithm,
                    stop_after_first=bool(case["stop_after_first"]),
                    max_solutions_to_store=1,
                )

                protocol_limit = (
                    "без лимита"
                    if case["time_limit"] is None
                    else f"time_limit={case['time_limit']}s"
                )
                case_stats.append((algorithm, repeat, stats, protocol_limit))

        found_lengths = [s.solution_length for _, _, s, _ in case_stats if s.found and s.solution_length > 0]
        best_length = min(found_lengths) if found_lengths else None

        for algorithm, repeat, stats, protocol_limit in case_stats:
            rows.append(
                stats_to_row(
                    task="hamiltonian_path",
                    instance=str(case["name"]),
                    algorithm=algorithm,
                    stats=stats,
                    protocol_limit=protocol_limit,
                    repeat=repeat,
                    search_mode=str(case["search_mode"]),
                    best_length=best_length,
                    instance_details=details,
                )
            )

    return rows


# ============================================================
# Исследование задачи 2: пятнашки
# ============================================================

def run_puzzle_experiments() -> List[Dict[str, object]]:
    """Запускает исследование для пятнашек 4x4.

    Используются одинаковые заранее сгенерированные состояния. BFS ограничен
    по числу раскрытых состояний, потому что он быстро расходует память.
    """

    test_cases = [
        {
            "name": "scramble_8",
            "state": Puzzle15.random_state(8, seed=8),
            "greedy_max_nodes": 100_000,
            "bfs_max_nodes": 200_000,
            "ida_time_limit": 5.0,
            "backjumping_time_limit": 5.0,
            "backjumping_max_depth": 80,
        },
        {
            "name": "scramble_12",
            "state": Puzzle15.random_state(12, seed=12),
            "greedy_max_nodes": 100_000,
            "bfs_max_nodes": 200_000,
            "ida_time_limit": 5.0,
            "backjumping_time_limit": 5.0,
            "backjumping_max_depth": 80,
        },
        {
            "name": "scramble_20",
            "state": Puzzle15.random_state(20, seed=20),
            "greedy_max_nodes": 100_000,
            "bfs_max_nodes": 200_000,
            "ida_time_limit": 5.0,
            "backjumping_time_limit": 5.0,
            "backjumping_max_depth": 80,
        },
    ]

    rows: List[Dict[str, object]] = []

    for case in test_cases:
        case_stats: List[Tuple[str, SearchStats, str]] = []
        state: State = case["state"]
        details = f"state={state}; manhattan={Puzzle15.manhattan(state)}"

        for algorithm in PUZZLE_ALGORITHMS:
            if algorithm == "Greedy Manhattan":
                _, stats = Puzzle15.greedy_manhattan(state, max_nodes=case["greedy_max_nodes"])
                protocol_limit = f"max_nodes={case['greedy_max_nodes']}"
            elif algorithm == "BFS":
                _, stats = Puzzle15.bfs(state, max_nodes=case["bfs_max_nodes"])
                protocol_limit = f"max_nodes={case['bfs_max_nodes']}"
            elif algorithm == "IDA*":
                _, stats = Puzzle15.ida_star(state, max_seconds=case["ida_time_limit"])
                protocol_limit = f"time_limit={case['ida_time_limit']}s"
            else:
                _, stats = Puzzle15.backjumping_dfs(
                    state,
                    max_depth=case["backjumping_max_depth"],
                    max_seconds=case["backjumping_time_limit"],
                )
                protocol_limit = (
                    f"time_limit={case['backjumping_time_limit']}s, "
                    f"max_depth={case['backjumping_max_depth']}"
                )

            case_stats.append((algorithm, stats, protocol_limit))

        found_lengths = [s.solution_length for _, s, _ in case_stats if s.found and s.solution_length > 0]
        best_length = min(found_lengths) if found_lengths else None

        for algorithm, stats, protocol_limit in case_stats:
            rows.append(
                stats_to_row(
                    task="15_puzzle",
                    instance=str(case["name"]),
                    algorithm=algorithm,
                    stats=stats,
                    protocol_limit=protocol_limit,
                    repeat=1,
                    search_mode="single_solution",
                    best_length=best_length,
                    instance_details=details,
                )
            )

    return rows


# ============================================================
# Запуск
# ============================================================

def main() -> None:
    output_dir = Path("outputs_fixed_colored")
    output_dir.mkdir(exist_ok=True)

    rows: List[Dict[str, object]] = []
    rows.extend(run_hamiltonian_experiments())
    rows.extend(run_puzzle_experiments())

    print_table(rows)

    results_file = output_dir / "optimization_lab_results_fixed.csv"
    summary_file = output_dir / "optimization_lab_summary_fixed.csv"

    save_csv(rows, results_file)
    summary_rows = summarize(rows)
    save_csv(summary_rows, summary_file)
    chart_files = save_all_charts(summary_rows, output_dir)

    bad_rows = [row for row in rows if row["generated_ge_expanded"] != "yes"]

    print(f"\nCSV с полными результатами: {results_file.resolve()}")
    print(f"CSV со средними значениями: {summary_file.resolve()}")

    print("\nКлюч к интерпретации:")
    print("- search_mode: режим запуска: полный перебор, лимитированный полный перебор или поиск первого решения.")
    print("- total_solutions: сколько решений найдено; для полного перебора это важная метрика.")
    print("- completed: 1 — перебор завершён полностью, 0 — остановлен лимитом.")
    print("- generated: сколько состояний-кандидатов создано, включая стартовое состояние.")
    print("- expanded: сколько состояний реально раскрыто.")
    print("- pruned: сколько кандидатов отброшено проверками.")
    print("- max_frontier: оценка памяти: максимум очереди, стека или глубины пути.")
    print("- generated_ge_expanded: проверка корректности счётчиков; должно быть yes.")

    if bad_rows:
        print("\nВНИМАНИЕ: найдены строки с некорректными счётчиками generated < expanded:")
        for row in bad_rows:
            print(f"- {row['task']} / {row['instance']} / {row['algorithm']}")
    else:
        print("\nПроверка счётчиков пройдена: во всех строках generated >= expanded.")

    print("\nФайлы графиков сохранены в папку outputs_fixed:")
    for chart_file in chart_files:
        print(f"- {chart_file.name}")


if __name__ == "__main__":
    main()
