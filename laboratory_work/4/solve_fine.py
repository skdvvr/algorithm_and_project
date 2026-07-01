#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
solve.py

Интерактивная программа для лабораторной работы:
"Исследование алгоритмов оптимизации полного перебора с помощью
техник отсечения ветвей и эвристических функций".

Реализованы две задачи.

1. Гамильтонов путь на прямоугольной сетке:
   - Backtracking;
   - Backtracking + эвристика Варнсдорфа;
   - Backtracking + отсечение по связности;
   - Backtracking + Backjumping.

2. Пятнашки:
   - Greedy Manhattan;
   - BFS;
   - IDA*;
   - Backjumping DFS.

Запуск:
    python solve.py

Требования:
    Python 3.10+
    Только стандартная библиотека.
"""

from __future__ import annotations

import heapq
import math
import random
import time
import tkinter as tk
from collections import deque
from dataclasses import dataclass
from tkinter import messagebox, ttk
from typing import Dict, List, Optional, Set, Tuple


Cell = Tuple[int, int]
State = Tuple[int, ...]


@dataclass
class SearchStats:
    algorithm: str
    found: bool = False
    total_solutions: int = 0
    completed: bool = True
    solution_length: int = 0
    generated: int = 0
    expanded: int = 0
    pruned: int = 0
    max_frontier: int = 0
    max_depth: int = 0
    elapsed: float = 0.0
    notes: str = ""

    def as_text(self) -> str:
        return (
            f"Алгоритм: {self.algorithm}\n"
            f"Решение найдено: {'да' if self.found else 'нет'}\n"
            f"Всего найдено решений: {self.total_solutions}\n"
            f"Перебор завершён полностью: {'да' if self.completed else 'нет'}\n"
            f"Длина решения: {self.solution_length}\n"
            f"Сгенерировано состояний: {self.generated}\n"
            f"Раскрыто состояний: {self.expanded}\n"
            f"Отсечено ветвей: {self.pruned}\n"
            f"Макс. очередь/стек: {self.max_frontier}\n"
            f"Макс. глубина: {self.max_depth}\n"
            f"Время: {self.elapsed:.6f} сек.\n"
            f"{self.notes}"
        )


# ============================================================
# 1. Гамильтонов путь
# ============================================================

class HamiltonianSolver:
    """
    Поиск гамильтонова пути от start до finish через все свободные клетки.

    Важно:
    - time_limit не является частью алгоритма;
    - в GUI он нужен только чтобы пользователь мог остановить слишком долгий запуск;
    - если time_limit=None, поиск идёт без ограничения времени.
    """

    BASE_DIRECTIONS = ((1, 0), (-1, 0), (0, 1), (0, -1))

    def __init__(
        self,
        rows: int,
        cols: int,
        start: Cell,
        finish: Cell,
        blocked: Optional[Set[Cell]] = None,
        time_limit: Optional[float] = None,
        randomize_moves: bool = False,
        seed: Optional[int] = None,
    ):
        self.rows = rows
        self.cols = cols
        self.start = start
        self.finish = finish
        self.blocked = blocked or set()
        self.free_cells = {
            (r, c)
            for r in range(rows)
            for c in range(cols)
            if (r, c) not in self.blocked
        }
        self.target_len = len(self.free_cells)
        self.time_limit = time_limit
        self.randomize_moves = randomize_moves
        self.rng = random.Random(seed)
        self.t0 = 0.0
        self.stats = SearchStats(algorithm="")

    def inside(self, cell: Cell) -> bool:
        r, c = cell
        return 0 <= r < self.rows and 0 <= c < self.cols and cell not in self.blocked

    def neighbors(self, cell: Cell) -> List[Cell]:
        r, c = cell
        result = []
        for dr, dc in self.BASE_DIRECTIONS:
            nxt = (r + dr, c + dc)
            if self.inside(nxt):
                result.append(nxt)
        if self.randomize_moves:
            self.rng.shuffle(result)
        return result

    def timed_out(self) -> bool:
        return self.time_limit is not None and time.perf_counter() - self.t0 > self.time_limit

    def unvisited_degree(self, cell: Cell, visited: Set[Cell]) -> int:
        return sum(1 for n in self.neighbors(cell) if n not in visited)

    def reachable_unvisited_count(self, current: Cell, visited: Set[Cell]) -> int:
        """
        Проверка связности: все непосещённые клетки должны оставаться достижимыми
        из текущей клетки. Если часть поля уже отрезана, ветвь бесполезна.
        """
        allowed = (self.free_cells - visited) | {current}
        q = deque([current])
        seen = {current}

        while q:
            v = q.popleft()
            for u in self.neighbors(v):
                if u in allowed and u not in seen:
                    seen.add(u)
                    q.append(u)

        return len(seen)

    def connectivity_ok(self, current: Cell, visited: Set[Cell]) -> bool:
        remaining_plus_current = self.target_len - len(visited) + 1
        return self.reachable_unvisited_count(current, visited) == remaining_plus_current

    def backjumping_ok(self, current: Cell, visited: Set[Cell]) -> bool:
        """
        Учебная реализация интеллектуального возврата для гамильтонова пути.

        Идея:
        если в непосещённой части появились клетки, которые уже невозможно
        корректно включить в единственный путь, ветвь сразу отбрасывается.

        Используются два признака:
        1. изоляция непосещённой клетки;
        2. слишком большое количество вынужденных листьев.
        """
        leaves = 0

        for cell in self.free_cells - visited:
            deg = self.unvisited_degree(cell, visited)

            # Финиш может быть конечной клеткой, поэтому к нему мягче требования.
            if cell == self.finish:
                if deg == 0 and len(visited) + 1 < self.target_len:
                    self.stats.pruned += 1
                    return False
                continue

            # Непосещённая клетка без выходов уже потеряна.
            if deg == 0:
                return False

            # В гамильтоновом пути не может быть много вынужденных концов.
            if deg == 1:
                leaves += 1
                if leaves > 2:
                    return False

        return True

    def ordered_moves(self, current: Cell, visited: Set[Cell], warnsdorff: bool) -> List[Cell]:
        moves = [n for n in self.neighbors(current) if n not in visited]

        # В финиш нельзя приходить раньше последнего шага.
        if len(visited) + 1 < self.target_len:
            moves = [m for m in moves if m != self.finish]

        if warnsdorff:
            # Эвристика Варнсдорфа:
            # сначала идём туда, где после хода меньше всего вариантов продолжения.
            moves.sort(key=lambda x: self.unvisited_degree(x, visited | {x}))

        return moves

    def _initial_state_error(self) -> Optional[str]:
        """Быстрая проверка, есть ли смысл запускать перебор."""
        if self.start not in self.free_cells or self.finish not in self.free_cells:
            return "Старт или финиш находится в стене."

        # Простая проверка паритета.
        # На шахматной раскраске путь через все клетки чередует цвета.
        # Если число свободных клеток нечётное, старт и финиш должны быть одного цвета.
        # Если чётное — разных цветов.
        start_color = (self.start[0] + self.start[1]) % 2
        finish_color = (self.finish[0] + self.finish[1]) % 2
        if self.target_len % 2 == 0 and start_color == finish_color:
            return "Решения нет по паритету: чётное число клеток требует разные цвета старта и финиша."
        if self.target_len % 2 == 1 and start_color != finish_color:
            return "Решения нет по паритету: нечётное число клеток требует одинаковые цвета старта и финиша."

        return None

    def solve_all(
        self,
        algorithm: str,
        max_solutions_to_store: Optional[int] = 200,
        stop_after_first: bool = False,
    ) -> Tuple[List[List[Cell]], SearchStats]:
        """
        Полный перебор гамильтоновых путей.

        В старой версии поиск останавливался на первом правильном пути.
        По заданию же базовый перебор должен породить все пути из старта
        в финиш, поэтому здесь DFS продолжает работу после найденного
        решения и считает все найденные варианты.

        max_solutions_to_store ограничивает только память GUI: статистика
        total_solutions всё равно считает все найденные решения до конца
        перебора или до пользовательского лимита времени.
        """
        use_warnsdorff = algorithm == "Backtracking + Warnsdorff"
        use_connectivity = algorithm == "Backtracking + Connectivity"
        use_backjumping = algorithm == "Backtracking + Backjumping"

        self.t0 = time.perf_counter()
        self.stats = SearchStats(algorithm=algorithm)
        stored_solutions: List[List[Cell]] = []

        error = self._initial_state_error()
        if error is not None:
            self.stats.elapsed = time.perf_counter() - self.t0
            self.stats.notes = error
            return stored_solutions, self.stats

        path: List[Cell] = [self.start]
        visited: Set[Cell] = {self.start}

        def can_store_more() -> bool:
            return max_solutions_to_store is None or len(stored_solutions) < max_solutions_to_store

        def dfs(current: Cell) -> bool:
            """Возвращает True только когда нужно принудительно остановить весь поиск."""
            if self.timed_out():
                self.stats.completed = False
                self.stats.notes = "Остановлено по пользовательскому лимиту времени."
                return True

            self.stats.expanded += 1
            self.stats.max_depth = max(self.stats.max_depth, len(path))
            self.stats.max_frontier = max(self.stats.max_frontier, len(path))

            if len(path) == self.target_len:
                if current == self.finish:
                    self.stats.total_solutions += 1
                    self.stats.found = True
                    self.stats.solution_length = len(path)
                    if can_store_more():
                        stored_solutions.append(path.copy())
                    return stop_after_first

                self.stats.pruned += 1
                return False

            if use_connectivity and not self.connectivity_ok(current, visited):
                self.stats.pruned += 1
                return False

            if use_backjumping and not self.backjumping_ok(current, visited):
                self.stats.pruned += 1
                return False

            moves = self.ordered_moves(current, visited, use_warnsdorff)
            self.stats.generated += len(moves)

            for nxt in moves:
                visited.add(nxt)
                path.append(nxt)

                should_stop = dfs(nxt)

                path.pop()
                visited.remove(nxt)

                if should_stop:
                    return True

            return False

        dfs(self.start)
        self.stats.elapsed = time.perf_counter() - self.t0

        if not self.stats.notes:
            if self.stats.completed:
                self.stats.notes = f"Полный перебор завершён. Найдено решений: {self.stats.total_solutions}."
            else:
                self.stats.notes = f"Перебор остановлен. Найдено решений: {self.stats.total_solutions}."

        if self.stats.total_solutions > len(stored_solutions):
            self.stats.notes += (
                f"\nВ памяти сохранено только {len(stored_solutions)} решений "
                "для просмотра в интерфейсе."
            )

        return stored_solutions, self.stats

    def solve(self, algorithm: str) -> Tuple[Optional[List[Cell]], SearchStats]:
        """
        Совместимость со старым кодом: возвращает первое сохранённое решение,
        но статистика теперь считается по полному перебору всех решений.
        """
        solutions, stats = self.solve_all(algorithm=algorithm, max_solutions_to_store=1)
        return (solutions[0] if solutions else None), stats


# ============================================================
# 2. Пятнашки
# ============================================================

class Puzzle15:
    goal: State = tuple(list(range(1, 16)) + [0])
    goal_pos: Dict[int, Tuple[int, int]] = {
        **{value: ((value - 1) // 4, (value - 1) % 4) for value in range(1, 16)},
        0: (3, 3),
    }

    @staticmethod
    def manhattan(state: State) -> int:
        result = 0
        for i, value in enumerate(state):
            if value == 0:
                continue
            r, c = divmod(i, 4)
            gr, gc = Puzzle15.goal_pos[value]
            result += abs(r - gr) + abs(c - gc)
        return result

    @staticmethod
    def inversion_count(state: State) -> int:
        arr = [x for x in state if x != 0]
        inv = 0
        for i in range(len(arr)):
            for j in range(i + 1, len(arr)):
                if arr[i] > arr[j]:
                    inv += 1
        return inv

    @staticmethod
    def is_solvable(state: State) -> bool:
        inv = Puzzle15.inversion_count(state)
        blank_row_from_bottom = 4 - (state.index(0) // 4)
        return (blank_row_from_bottom % 2 == 0) != (inv % 2 == 0)

    @staticmethod
    def neighbors(state: State, prev_zero: Optional[int] = None) -> List[Tuple[State, str, int]]:
        z = state.index(0)
        r, c = divmod(z, 4)

        result = []
        for dr, dc, move in ((-1, 0, "U"), (1, 0, "D"), (0, -1, "L"), (0, 1, "R")):
            nr, nc = r + dr, c + dc
            if 0 <= nr < 4 and 0 <= nc < 4:
                nz = nr * 4 + nc

                # prev_zero нужен для DFS/IDA*, чтобы не делать немедленный обратный ход.
                if prev_zero is not None and nz == prev_zero:
                    continue

                arr = list(state)
                arr[z], arr[nz] = arr[nz], arr[z]
                result.append((tuple(arr), move, z))

        return result

    @staticmethod
    def reconstruct(parent: Dict[State, Tuple[Optional[State], str]], state: State) -> List[State]:
        path = [state]
        while parent[state][0] is not None:
            state = parent[state][0]  # type: ignore[index]
            path.append(state)
        return list(reversed(path))

    @staticmethod
    def greedy_manhattan(start: State, max_nodes: Optional[int] = None) -> Tuple[Optional[List[State]], SearchStats]:
        """
        Основной алгоритм по условию:
        для каждой костяшки считается манхэттенское расстояние,
        затем выбирается состояние с минимальной суммарной оценкой h(n).
        Это жадный best-first search, не гарантирующий минимум ходов.
        """
        t0 = time.perf_counter()
        stats = SearchStats(algorithm="Greedy Manhattan")

        if not Puzzle15.is_solvable(start):
            stats.elapsed = time.perf_counter() - t0
            stats.notes = "Расстановка нерешаема."
            return None, stats

        heap: List[Tuple[int, int, State]] = []
        counter = 0
        heapq.heappush(heap, (Puzzle15.manhattan(start), counter, start))

        parent: Dict[State, Tuple[Optional[State], str]] = {start: (None, "")}
        seen = {start}
        depth = {start: 0}

        while heap and (max_nodes is None or stats.expanded < max_nodes):
            stats.max_frontier = max(stats.max_frontier, len(heap))
            _, _, state = heapq.heappop(heap)
            stats.expanded += 1
            stats.max_depth = max(stats.max_depth, depth[state])

            if state == Puzzle15.goal:
                path = Puzzle15.reconstruct(parent, state)
                stats.found = True
                stats.total_solutions = 1
                stats.solution_length = len(path) - 1
                stats.elapsed = time.perf_counter() - t0
                return path, stats

            for nxt, move, _ in Puzzle15.neighbors(state):
                if nxt not in seen:
                    seen.add(nxt)
                    parent[nxt] = (state, move)
                    depth[nxt] = depth[state] + 1
                    counter += 1
                    heapq.heappush(heap, (Puzzle15.manhattan(nxt), counter, nxt))
                    stats.generated += 1

        stats.elapsed = time.perf_counter() - t0
        if max_nodes is not None and stats.expanded >= max_nodes:
            stats.completed = False
            stats.notes = "Остановлено по лимиту узлов."
        else:
            stats.notes = "Решение не найдено."
        return None, stats

    @staticmethod
    def bfs(start: State, max_nodes: Optional[int] = None) -> Tuple[Optional[List[State]], SearchStats]:
        t0 = time.perf_counter()
        stats = SearchStats(algorithm="BFS")

        if not Puzzle15.is_solvable(start):
            stats.elapsed = time.perf_counter() - t0
            stats.notes = "Расстановка нерешаема."
            return None, stats

        q = deque([start])
        parent: Dict[State, Tuple[Optional[State], str]] = {start: (None, "")}
        depth = {start: 0}

        while q and (max_nodes is None or stats.expanded < max_nodes):
            stats.max_frontier = max(stats.max_frontier, len(q))
            state = q.popleft()
            stats.expanded += 1
            stats.max_depth = max(stats.max_depth, depth[state])

            if state == Puzzle15.goal:
                path = Puzzle15.reconstruct(parent, state)
                stats.found = True
                stats.total_solutions = 1
                stats.solution_length = len(path) - 1
                stats.elapsed = time.perf_counter() - t0
                return path, stats

            for nxt, move, _ in Puzzle15.neighbors(state):
                if nxt not in parent:
                    parent[nxt] = (state, move)
                    depth[nxt] = depth[state] + 1
                    q.append(nxt)
                    stats.generated += 1

        stats.elapsed = time.perf_counter() - t0
        if max_nodes is not None and stats.expanded >= max_nodes:
            stats.completed = False
            stats.notes = "Остановлено по лимиту узлов."
        else:
            stats.notes = "Очередь исчерпана."
        return None, stats

    @staticmethod
    def ida_star(start: State, max_seconds: Optional[float] = None) -> Tuple[Optional[List[State]], SearchStats]:
        """
        IDA*: итеративное углубление по порогу f(n)=g(n)+h(n),
        где h(n) — манхэттенское расстояние.
        """
        t0 = time.perf_counter()
        stats = SearchStats(algorithm="IDA*")

        if not Puzzle15.is_solvable(start):
            stats.elapsed = time.perf_counter() - t0
            stats.notes = "Расстановка нерешаема."
            return None, stats

        bound = Puzzle15.manhattan(start)
        path = [start]

        def search(g: int, prev_zero: Optional[int]) -> Tuple[bool, int]:
            if max_seconds is not None and time.perf_counter() - t0 > max_seconds:
                stats.completed = False
                stats.notes = "Остановлено по лимиту времени."
                return False, math.inf

            state = path[-1]
            h = Puzzle15.manhattan(state)
            f = g + h

            if f > bound:
                stats.pruned += 1
                return False, f

            if state == Puzzle15.goal:
                return True, f

            stats.expanded += 1
            stats.max_depth = max(stats.max_depth, g)
            stats.max_frontier = max(stats.max_frontier, len(path))

            neigh = Puzzle15.neighbors(state, prev_zero)
            neigh.sort(key=lambda item: Puzzle15.manhattan(item[0]))
            stats.generated += len(neigh)

            minimum = math.inf
            for nxt, _, new_prev_zero in neigh:
                if nxt in path:
                    stats.pruned += 1
                    continue

                path.append(nxt)
                found, temp = search(g + 1, new_prev_zero)

                if found:
                    return True, temp

                path.pop()

                if temp < minimum:
                    minimum = temp

            return False, minimum

        while True:
            found, next_bound = search(0, None)

            if found:
                stats.found = True
                stats.total_solutions = 1
                stats.solution_length = len(path) - 1
                stats.elapsed = time.perf_counter() - t0
                return path.copy(), stats

            if next_bound == math.inf:
                stats.elapsed = time.perf_counter() - t0
                if not stats.notes:
                    stats.notes = "Решение не найдено."
                return None, stats

            bound = next_bound

    @staticmethod
    def backjumping_dfs(
        start: State,
        max_depth: Optional[int] = None,
        max_seconds: Optional[float] = None,
    ) -> Tuple[Optional[List[State]], SearchStats]:
        """
        Backjumping DFS для пятнашек.

        Реализация учебная:
        - используется поиск в глубину с итеративным увеличением предельной глубины;
        - немедленный обратный ход запрещается;
        - если h(n) больше оставшейся глубины, ветвь отсекается;
        - это соответствует интеллектуальному возврату: алгоритм не продолжает
          заведомо бесполезную ветвь.
        """
        t0 = time.perf_counter()
        stats = SearchStats(algorithm="Backjumping DFS")

        if not Puzzle15.is_solvable(start):
            stats.elapsed = time.perf_counter() - t0
            stats.notes = "Расстановка нерешаема."
            return None, stats

        path = [start]
        visited = {start}

        def dfs(limit: int, prev_zero: Optional[int]) -> bool:
            if max_seconds is not None and time.perf_counter() - t0 > max_seconds:
                stats.completed = False
                stats.notes = "Остановлено по лимиту времени."
                return False

            state = path[-1]
            depth = len(path) - 1
            h = Puzzle15.manhattan(state)

            stats.max_depth = max(stats.max_depth, depth)
            stats.max_frontier = max(stats.max_frontier, len(path))

            if h == 0:
                return True

            # Интеллектуальный возврат:
            # даже в лучшем случае не успеем дойти до цели за оставшиеся шаги.
            if depth + h > limit:
                stats.pruned += 1
                return False

            stats.expanded += 1

            neigh = Puzzle15.neighbors(state, prev_zero)
            neigh.sort(key=lambda item: Puzzle15.manhattan(item[0]))
            stats.generated += len(neigh)

            for nxt, _, new_prev_zero in neigh:
                if nxt in visited:
                    stats.pruned += 1
                    continue

                visited.add(nxt)
                path.append(nxt)

                if dfs(limit, new_prev_zero):
                    return True

                path.pop()
                visited.remove(nxt)

            return False

        start_bound = Puzzle15.manhattan(start)
        final_depth = max_depth if max_depth is not None else 80

        for limit in range(start_bound, final_depth + 1):
            path[:] = [start]
            visited.clear()
            visited.add(start)

            if dfs(limit, None):
                stats.found = True
                stats.total_solutions = 1
                stats.solution_length = len(path) - 1
                stats.elapsed = time.perf_counter() - t0
                return path.copy(), stats

            if max_seconds is not None and time.perf_counter() - t0 > max_seconds:
                break

        stats.elapsed = time.perf_counter() - t0
        if not stats.notes:
            stats.completed = False
            stats.notes = f"Решение не найдено до глубины {final_depth}."
        return None, stats

    @staticmethod
    def random_state(scramble_moves: int = 30, seed: Optional[int] = None) -> State:
        """
        Генерация решаемого состояния.

        Начинаем с целевого состояния и делаем scramble_moves случайных ходов.
        Поэтому полученная конфигурация гарантированно достижима.
        """
        rng = random.Random(seed)
        state = Puzzle15.goal
        prev_zero = None

        for _ in range(scramble_moves):
            neigh = Puzzle15.neighbors(state, prev_zero)
            state, _, prev_zero = rng.choice(neigh)

        return state


# ============================================================
# GUI
# ============================================================

class HamiltonianFrame(ttk.Frame):
    def __init__(self, parent):
        super().__init__(parent)

        self.rows = tk.IntVar(value=7)
        self.cols = tk.IntVar(value=7)
        self.time_limit = tk.StringVar(value="10")
        self.randomize_moves = tk.BooleanVar(value=True)

        self.algorithm = tk.StringVar(value="Backtracking")
        self.mode = tk.StringVar(value="start")

        self.start: Optional[Cell] = None
        self.finish: Optional[Cell] = None
        self.blocked: Set[Cell] = set()
        self.solution: List[Cell] = []
        self.solutions: List[List[Cell]] = []
        self.solution_index = 0

        self.cell_size = 44

        self._build()

    def _build(self):
        controls = ttk.Frame(self)
        controls.pack(side=tk.LEFT, fill=tk.Y, padx=8, pady=8)

        ttk.Label(controls, text="Задача 1: Гамильтонов путь", font=("Arial", 12, "bold")).pack(anchor="w")

        ttk.Label(controls, text="N:").pack(anchor="w", pady=(8, 0))
        ttk.Entry(controls, textvariable=self.rows, width=10).pack(anchor="w")

        ttk.Label(controls, text="M:").pack(anchor="w", pady=(8, 0))
        ttk.Entry(controls, textvariable=self.cols, width=10).pack(anchor="w")

        ttk.Label(controls, text="Лимит времени, сек\n(пусто = без ограничения):").pack(anchor="w", pady=(8, 0))
        ttk.Entry(controls, textvariable=self.time_limit, width=10).pack(anchor="w")

        ttk.Checkbutton(
            controls,
            text="Случайный порядок ходов\n(честнее для базового перебора)",
            variable=self.randomize_moves,
        ).pack(anchor="w", pady=(8, 0))

        ttk.Label(controls, text="Клик задаёт:").pack(anchor="w", pady=(8, 0))
        ttk.Radiobutton(controls, text="Старт", value="start", variable=self.mode).pack(anchor="w")
        ttk.Radiobutton(controls, text="Финиш", value="finish", variable=self.mode).pack(anchor="w")
        ttk.Radiobutton(controls, text="Стена / свободно", value="block", variable=self.mode).pack(anchor="w")

        ttk.Label(controls, text="Алгоритм:").pack(anchor="w", pady=(8, 0))
        ttk.Combobox(
            controls,
            textvariable=self.algorithm,
            values=[
                "Backtracking",
                "Backtracking + Warnsdorff",
                "Backtracking + Connectivity",
                "Backtracking + Backjumping",
            ],
            state="readonly",
            width=28,
        ).pack(anchor="w")

        ttk.Button(controls, text="Пересоздать сетку", command=self.reset_grid).pack(fill=tk.X, pady=(12, 2))
        ttk.Button(controls, text="Найти все пути", command=self.solve).pack(fill=tk.X, pady=2)
        ttk.Button(controls, text="Предыдущее решение", command=self.prev_solution).pack(fill=tk.X, pady=2)
        ttk.Button(controls, text="Следующее решение", command=self.next_solution).pack(fill=tk.X, pady=2)
        ttk.Button(controls, text="Очистить путь", command=self.clear_solution).pack(fill=tk.X, pady=2)

        self.info = tk.Text(controls, width=42, height=17)
        self.info.pack(pady=(8, 0))

        self.canvas = tk.Canvas(self, bg="white")
        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=8, pady=8)
        self.canvas.bind("<Button-1>", self.on_click)

        self.reset_grid()

    def reset_grid(self):
        self.start = None
        self.finish = None
        self.blocked.clear()
        self.solution.clear()
        self.solutions.clear()
        self.solution_index = 0
        self.draw()

    def clear_solution(self):
        self.solution.clear()
        self.solutions.clear()
        self.solution_index = 0
        self.draw()

    def show_solution(self, index: int):
        if not self.solutions:
            return

        self.solution_index = index % len(self.solutions)
        self.solution = self.solutions[self.solution_index]
        self.draw()

        self.info.insert(
            tk.END,
            f"\nПоказано решение {self.solution_index + 1} из {len(self.solutions)} сохранённых."
        )

    def next_solution(self):
        self.show_solution(self.solution_index + 1)

    def prev_solution(self):
        self.show_solution(self.solution_index - 1)

    def draw(self):
        self.canvas.delete("all")

        rows, cols = self.rows.get(), self.cols.get()

        for r in range(rows):
            for c in range(cols):
                x1 = c * self.cell_size
                y1 = r * self.cell_size
                x2 = x1 + self.cell_size
                y2 = y1 + self.cell_size
                cell = (r, c)

                color = "white"
                if cell in self.blocked:
                    color = "#333333"
                if cell in self.solution:
                    color = "#9ecae1"
                if cell == self.start:
                    color = "#39b54a"
                if cell == self.finish:
                    color = "#e74c3c"

                self.canvas.create_rectangle(x1, y1, x2, y2, fill=color, outline="gray")

                if cell in self.solution:
                    self.canvas.create_text(
                        (x1 + x2) / 2,
                        (y1 + y2) / 2,
                        text=str(self.solution.index(cell)),
                        font=("Arial", 7),
                    )

        self.canvas.config(scrollregion=(0, 0, cols * self.cell_size, rows * self.cell_size))

    def on_click(self, event):
        r = event.y // self.cell_size
        c = event.x // self.cell_size

        if not (0 <= r < self.rows.get() and 0 <= c < self.cols.get()):
            return

        cell = (r, c)
        mode = self.mode.get()

        if mode == "start":
            self.start = cell
            self.blocked.discard(cell)
            if self.finish == cell:
                self.finish = None
        elif mode == "finish":
            self.finish = cell
            self.blocked.discard(cell)
            if self.start == cell:
                self.start = None
        else:
            if cell != self.start and cell != self.finish:
                if cell in self.blocked:
                    self.blocked.remove(cell)
                else:
                    self.blocked.add(cell)

        self.solution.clear()
        self.solutions.clear()
        self.solution_index = 0
        self.draw()

    def parse_time_limit(self) -> Optional[float]:
        value = self.time_limit.get().strip()
        if not value:
            return None

        try:
            parsed = float(value)
            if parsed <= 0:
                return None
            return parsed
        except ValueError:
            messagebox.showwarning("Некорректный лимит", "Введите число секунд или оставьте поле пустым.")
            return None

    def solve(self):
        if self.start is None or self.finish is None:
            messagebox.showwarning("Нет данных", "Задайте стартовую и финишную клетки.")
            return

        solver = HamiltonianSolver(
            rows=self.rows.get(),
            cols=self.cols.get(),
            start=self.start,
            finish=self.finish,
            blocked=self.blocked,
            time_limit=self.parse_time_limit(),
            randomize_moves=self.randomize_moves.get(),
        )

        # Храним ограниченное число решений, чтобы GUI не съел слишком много памяти.
        # Сам счётчик stats.total_solutions считает все найденные решения до конца перебора
        # или до лимита времени.
        self.solutions, stats = solver.solve_all(
            self.algorithm.get(),
            max_solutions_to_store=200,
        )

        self.solution_index = 0
        self.solution = self.solutions[0] if self.solutions else []
        self.draw()

        self.info.delete("1.0", tk.END)
        self.info.insert(tk.END, stats.as_text())
        if self.solutions:
            self.info.insert(
                tk.END,
                f"\nПоказано решение 1 из {len(self.solutions)} сохранённых."
            )


class PuzzleFrame(ttk.Frame):
    def __init__(self, parent):
        super().__init__(parent)

        self.state: State = Puzzle15.goal
        self.solution: List[State] = []
        self.algorithm = tk.StringVar(value="IDA*")
        self.scramble = tk.IntVar(value=30)
        self.selected_index: Optional[int] = None

        self._build()

    def _build(self):
        controls = ttk.Frame(self)
        controls.pack(side=tk.LEFT, fill=tk.Y, padx=8, pady=8)

        ttk.Label(controls, text="Задача 2: Пятнашки", font=("Arial", 12, "bold")).pack(anchor="w")

        ttk.Label(controls, text="Алгоритм:").pack(anchor="w", pady=(8, 0))
        ttk.Combobox(
            controls,
            textvariable=self.algorithm,
            values=["Greedy Manhattan", "BFS", "IDA*", "Backjumping DFS"],
            state="readonly",
            width=24,
        ).pack(anchor="w")

        ttk.Label(controls, text="Ходов перемешивания\n(генерация решаемого поля):").pack(anchor="w", pady=(8, 0))
        ttk.Entry(controls, textvariable=self.scramble, width=10).pack(anchor="w")

        ttk.Button(controls, text="Случайная", command=self.randomize).pack(fill=tk.X, pady=(12, 2))
        ttk.Button(controls, text="Эталон", command=self.set_goal).pack(fill=tk.X, pady=2)
        ttk.Button(controls, text="Решить", command=self.solve).pack(fill=tk.X, pady=2)
        

        self.info = tk.Text(controls, width=42, height=18)
        self.info.pack(pady=(8, 0))

        board = ttk.Frame(self)
        board.pack(side=tk.LEFT, padx=20, pady=20)

        self.buttons: List[tk.Button] = []
        for i in range(16):
            btn = tk.Button(board, width=5, height=2, font=("Arial", 18, "bold"))
            btn.grid(row=i // 4, column=i % 4, padx=3, pady=3)
            btn.config(command=lambda idx=i: self.tile_click(idx))
            self.buttons.append(btn)

        self.draw()

    def draw(self):
        for i, value in enumerate(self.state):
            btn = self.buttons[i]
            if value == 0:
                btn.config(text="", bg="#dddddd")
            else:
                btn.config(text=str(value), bg="#f5f5f5")

            if self.selected_index == i:
                btn.config(bg="#b3d9ff")

    def tile_click(self, idx: int):
        if self.selected_index is None:
            self.selected_index = idx
        else:
            arr = list(self.state)
            arr[self.selected_index], arr[idx] = arr[idx], arr[self.selected_index]
            self.state = tuple(arr)
            self.selected_index = None
            self.solution.clear()
            self.step = 0

        self.draw()

    def randomize(self):
        self.state = Puzzle15.random_state(self.scramble.get())
        self.solution.clear()
        self.step = 0
        self.selected_index = None
        self.draw()

    def set_goal(self):
        self.state = Puzzle15.goal
        self.solution.clear()
        self.step = 0
        self.selected_index = None
        self.draw()

    def solve(self):
        alg = self.algorithm.get()

        # В пользовательском интерфейсе запускаем без искусственных ограничений.
        if alg == "Greedy Manhattan":
            solution, stats = Puzzle15.greedy_manhattan(self.state, max_nodes=None)
        elif alg == "BFS":
            solution, stats = Puzzle15.bfs(self.state, max_nodes=None)
        elif alg == "IDA*":
            solution, stats = Puzzle15.ida_star(self.state, max_seconds=None)
        else:
            solution, stats = Puzzle15.backjumping_dfs(self.state, max_depth=None, max_seconds=None)

        self.solution = solution or []
        self.step = 0

        if self.solution:
            self.state = self.solution[0]

        self.draw()

        self.info.delete("1.0", tk.END)
        self.info.insert(tk.END, stats.as_text())
        self.info.insert(tk.END, f"\nМанхэттенское расстояние: {Puzzle15.manhattan(self.state)}")

    


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Оптимизация полного перебора: отсечения и эвристики")
        self.geometry("1080x640")

        notebook = ttk.Notebook(self)
        notebook.pack(fill=tk.BOTH, expand=True)

        notebook.add(HamiltonianFrame(notebook), text="Гамильтонов путь")
        notebook.add(PuzzleFrame(notebook), text="Пятнашки")


if __name__ == "__main__":
    App().mainloop()
