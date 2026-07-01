#!/usr/bin/env python3
# -*- coding: utf-8 -*-


from __future__ import annotations

import heapq
import math
import random
import time
import tkinter as tk
from collections import deque
from dataclasses import dataclass
from tkinter import messagebox, ttk
from typing import Deque, Dict, Iterable, List, Optional, Set, Tuple

Cell = Tuple[int, int]
State = Tuple[int, ...]


@dataclass
class SearchStats:
    """Единая статистика для всех алгоритмов.

    Правила подсчёта:
    - generated: сколько состояний-кандидатов было создано алгоритмом.
      Начальное состояние тоже считается сгенерированным.
    - expanded: сколько состояний реально раскрыто, то есть для них
      были просмотрены следующие ходы.
    - pruned: сколько созданных кандидатов было отброшено проверками.

    Поэтому для корректного запуска должно выполняться:
        generated >= expanded
    """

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
# 1. Гамильтонов путь на прямоугольной сетке
# ============================================================

class HamiltonianSolver:
    """Поиск пути через все свободные клетки от start до finish.

    Свободная клетка должна быть посещена ровно один раз.
    Финишная клетка должна быть последней клеткой пути.
    """

    # Фиксированный порядок нужен для воспроизводимых результатов.
    # Случайность можно включить вручную, но её нельзя использовать в отчёте
    # без указания seed.
    BASE_DIRECTIONS: Tuple[Cell, ...] = ((0, 1), (1, 0), (0, -1), (-1, 0))

    def __init__(
        self,
        rows: int,
        cols: int,
        start: Cell,
        finish: Cell,
        blocked: Optional[Set[Cell]] = None,
        time_limit: Optional[float] = None,
        randomize_moves: bool = False,
        seed: int = 42,
    ):
        self.rows = rows
        self.cols = cols
        self.start = start
        self.finish = finish
        self.blocked = blocked or set()
        self.time_limit = time_limit
        self.randomize_moves = randomize_moves
        self.rng = random.Random(seed)
        self.t0 = 0.0

        self.free_cells: Set[Cell] = {
            (r, c)
            for r in range(rows)
            for c in range(cols)
            if (r, c) not in self.blocked
        }
        self.target_len = len(self.free_cells)
        self.stats = SearchStats(algorithm="")

    def inside(self, cell: Cell) -> bool:
        r, c = cell
        return 0 <= r < self.rows and 0 <= c < self.cols and cell not in self.blocked

    def raw_neighbors(self, cell: Cell) -> List[Cell]:
        r, c = cell
        result: List[Cell] = []
        for dr, dc in self.BASE_DIRECTIONS:
            nxt = (r + dr, c + dc)
            if self.inside(nxt):
                result.append(nxt)
        if self.randomize_moves:
            self.rng.shuffle(result)
        return result

    def timed_out(self) -> bool:
        return self.time_limit is not None and time.perf_counter() - self.t0 >= self.time_limit

    def _initial_state_error(self) -> Optional[str]:
        if self.rows <= 0 or self.cols <= 0:
            return "Размеры сетки должны быть положительными."
        if self.start not in self.free_cells:
            return "Стартовая клетка находится вне поля или в стене."
        if self.finish not in self.free_cells:
            return "Финишная клетка находится вне поля или в стене."
        if self.start == self.finish and self.target_len > 1:
            return "Старт и финиш совпадают, но свободных клеток больше одной."

        # Необходимое условие существования гамильтонова пути на шахматной раскраске.
        start_color = (self.start[0] + self.start[1]) % 2
        finish_color = (self.finish[0] + self.finish[1]) % 2
        if self.target_len % 2 == 0 and start_color == finish_color:
            return "Решения нет по паритету: чётное число свободных клеток требует разные цвета старта и финиша."
        if self.target_len % 2 == 1 and start_color != finish_color:
            return "Решения нет по паритету: нечётное число свободных клеток требует одинаковые цвета старта и финиша."
        return None

    def _reachable_count_from(self, current: Cell, visited: Set[Cell]) -> int:
        """Сколько клеток остатка достижимы из current.

        Остаток состоит из текущей клетки и всех ещё непосещённых клеток.
        Если часть непосещённых клеток уже отрезана, продолжать ветвь бессмысленно.
        """
        allowed = (self.free_cells - visited) | {current}
        queue: Deque[Cell] = deque([current])
        seen: Set[Cell] = {current}

        while queue:
            v = queue.popleft()
            for u in self.raw_neighbors(v):
                if u in allowed and u not in seen:
                    seen.add(u)
                    queue.append(u)
        return len(seen)

    def connectivity_ok(self, current: Cell, visited: Set[Cell]) -> bool:
        expected = self.target_len - len(visited) + 1
        return self._reachable_count_from(current, visited) == expected

    def remaining_degree(self, cell: Cell, current: Cell, visited: Set[Cell]) -> int:
        """Степень клетки в графе оставшегося пути.

        Граф оставшегося пути содержит текущую клетку current и все непосещённые клетки.
        Уже посещённые клетки, кроме current, использовать нельзя.
        """
        allowed = (self.free_cells - visited) | {current}
        return sum(1 for n in self.raw_neighbors(cell) if n in allowed)

    def backjumping_ok(self, current: Cell, visited: Set[Cell]) -> bool:
        """Необходимые условия для интеллектуального возврата.

        Для оставшейся части пути фиксированы два конца: текущая клетка current
        и конечная клетка finish. Любая другая непосещённая клетка должна иметь
        хотя бы два возможных соединения в оставшемся графе: в неё нужно войти
        и из неё нужно выйти. Если это уже невозможно, ветвь отбрасывается сразу.
        """
        if not self.connectivity_ok(current, visited):
            return False

        remaining = self.free_cells - visited
        if not remaining:
            return True

        # Если финиш уже был достигнут раньше конца, такая ветвь невозможна.
        if current == self.finish and len(visited) != self.target_len:
            return False

        for cell in remaining:
            deg = self.remaining_degree(cell, current, visited)

            if cell == self.finish:
                # Финиш является концом пути, поэтому ему достаточно одного входа.
                if deg < 1:
                    return False
            else:
                # Любая другая ещё не посещённая клетка должна иметь вход и выход.
                if deg < 2:
                    return False

        return True

    def ordered_candidates(self, current: Cell, visited: Set[Cell], warnsdorff: bool) -> List[Cell]:
        candidates = self.raw_neighbors(current)

        if warnsdorff:
            def onward_degree(nxt: Cell) -> int:
                new_visited = visited | {nxt}
                return sum(
                    1
                    for u in self.raw_neighbors(nxt)
                    if u not in new_visited and not (u == self.finish and len(new_visited) < self.target_len)
                )
            candidates.sort(key=onward_degree)

        return candidates

    def solve_all(
        self,
        algorithm: str,
        *,
        stop_after_first: bool = False,
        max_solutions_to_store: int = 200,
    ) -> Tuple[List[List[Cell]], SearchStats]:
        """Запуск выбранного алгоритма.

        stop_after_first=False соответствует формулировке задания "породить все пути".
        stop_after_first=True удобен для демонстрации на 7x7, где полный перебор
        может быть слишком большим.
        """
        use_warnsdorff = algorithm == "Backtracking + Warnsdorff"
        use_connectivity = algorithm == "Backtracking + Connectivity"
        use_backjumping = algorithm == "Backtracking + Backjumping"

        self.t0 = time.perf_counter()
        self.stats = SearchStats(algorithm=algorithm, generated=1, max_frontier=1, max_depth=1)
        solutions: List[List[Cell]] = []

        error = self._initial_state_error()
        if error is not None:
            self.stats.elapsed = time.perf_counter() - self.t0
            self.stats.notes = error
            self.stats.found = self.start == self.finish and self.target_len == 1
            if self.stats.found:
                self.stats.total_solutions = 1
                self.stats.solution_length = 1
                solutions.append([self.start])
            return solutions, self.stats

        path: List[Cell] = [self.start]
        visited: Set[Cell] = {self.start}

        def store_solution() -> None:
            self.stats.total_solutions += 1
            self.stats.found = True
            self.stats.solution_length = len(path)
            if len(solutions) < max_solutions_to_store:
                solutions.append(path.copy())

        def candidate_allowed(nxt: Cell) -> bool:
            # Клетка уже находится в пути: её нельзя посещать повторно.
            if nxt in visited:
                return False
            # Финиш должен быть последней клеткой, иначе путь закончится раньше времени.
            if nxt == self.finish and len(path) + 1 != self.target_len:
                return False
            return True

        def dfs(current: Cell) -> bool:
            """Возвращает True, если весь поиск нужно остановить."""
            if self.timed_out():
                self.stats.completed = False
                self.stats.notes = "Остановлено по пользовательскому лимиту времени."
                return True

            self.stats.expanded += 1
            self.stats.max_depth = max(self.stats.max_depth, len(path))
            self.stats.max_frontier = max(self.stats.max_frontier, len(path))

            if len(path) == self.target_len:
                if current == self.finish:
                    store_solution()
                    return stop_after_first
                self.stats.pruned += 1
                return False

            candidates = self.ordered_candidates(current, visited, use_warnsdorff)
            for nxt in candidates:
                self.stats.generated += 1

                if not candidate_allowed(nxt):
                    self.stats.pruned += 1
                    continue

                visited.add(nxt)
                path.append(nxt)

                should_prune = False
                if use_connectivity and not self.connectivity_ok(nxt, visited):
                    should_prune = True
                elif use_backjumping and not self.backjumping_ok(nxt, visited):
                    should_prune = True

                if should_prune:
                    self.stats.pruned += 1
                    path.pop()
                    visited.remove(nxt)
                    continue

                should_stop = dfs(nxt)

                path.pop()
                visited.remove(nxt)

                if should_stop:
                    return True

            return False

        # Начальная проверка для алгоритмов с отсечениями.
        if use_connectivity and not self.connectivity_ok(self.start, visited):
            self.stats.pruned += 1
            self.stats.notes = "Свободные клетки изначально несвязны."
        elif use_backjumping and not self.backjumping_ok(self.start, visited):
            self.stats.pruned += 1
            self.stats.notes = "Начальное состояние отсекается Backjumping-проверкой."
        else:
            dfs(self.start)

        self.stats.elapsed = time.perf_counter() - self.t0

        if not self.stats.notes:
            if self.stats.completed:
                if stop_after_first:
                    if self.stats.found:
                        self.stats.notes = "Найдено первое решение. Поиск остановлен по выбранному режиму."
                    else:
                        self.stats.notes = "Перебор завершён, решение не найдено."
                else:
                    self.stats.notes = f"Полный перебор завершён. Найдено решений: {self.stats.total_solutions}."
            else:
                self.stats.notes = f"Перебор остановлен. Найдено решений: {self.stats.total_solutions}."

        if self.stats.total_solutions > len(solutions):
            self.stats.notes += (
                f"\nВ памяти сохранено только {len(solutions)} решений "
                "для просмотра в интерфейсе."
            )

        return solutions, self.stats

    def solve_first(self, algorithm: str) -> Tuple[Optional[List[Cell]], SearchStats]:
        solutions, stats = self.solve_all(algorithm, stop_after_first=True, max_solutions_to_store=1)
        return (solutions[0] if solutions else None), stats


# ============================================================
# 2. Пятнашки 4x4
# ============================================================

class Puzzle15:
    goal: State = tuple(list(range(1, 16)) + [0])
    goal_pos: Dict[int, Tuple[int, int]] = {
        **{value: ((value - 1) // 4, (value - 1) % 4) for value in range(1, 16)},
        0: (3, 3),
    }

    @staticmethod
    def manhattan(state: State) -> int:
        total = 0
        for index, value in enumerate(state):
            if value == 0:
                continue
            r, c = divmod(index, 4)
            gr, gc = Puzzle15.goal_pos[value]
            total += abs(r - gr) + abs(c - gc)
        return total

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
        # Для поля 4x4 конфигурация решаема, если:
        # - пустая клетка на нечётной строке снизу и число инверсий чётное;
        # - или пустая клетка на чётной строке снизу и число инверсий нечётное.
        return (blank_row_from_bottom % 2 == 1 and inv % 2 == 0) or (
            blank_row_from_bottom % 2 == 0 and inv % 2 == 1
        )

    @staticmethod
    def neighbors(state: State, prev_zero: Optional[int] = None) -> List[Tuple[State, str, int]]:
        z = state.index(0)
        r, c = divmod(z, 4)
        result: List[Tuple[State, str, int]] = []

        for dr, dc, move in ((-1, 0, "U"), (1, 0, "D"), (0, -1, "L"), (0, 1, "R")):
            nr, nc = r + dr, c + dc
            if 0 <= nr < 4 and 0 <= nc < 4:
                nz = nr * 4 + nc
                # Для DFS/IDA* запрещаем немедленно отменять предыдущий ход.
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
    def greedy_manhattan(
        start: State,
        max_nodes: Optional[int] = 300_000,
    ) -> Tuple[Optional[List[State]], SearchStats]:
        """Жадный best-first search с оценкой h(n) = Manhattan.

        Алгоритм быстрый, но не гарантирует минимальное число ходов.
        Для оптимального решения используются BFS или IDA*.
        """
        t0 = time.perf_counter()
        stats = SearchStats(algorithm="Greedy Manhattan", generated=1, max_frontier=1)

        if not Puzzle15.is_solvable(start):
            stats.elapsed = time.perf_counter() - t0
            stats.notes = "Расстановка нерешаема."
            return None, stats

        heap: List[Tuple[int, int, State]] = []
        counter = 0
        heapq.heappush(heap, (Puzzle15.manhattan(start), counter, start))
        parent: Dict[State, Tuple[Optional[State], str]] = {start: (None, "")}
        depth: Dict[State, int] = {start: 0}
        seen: Set[State] = {start}

        while heap:
            if max_nodes is not None and stats.expanded >= max_nodes:
                stats.completed = False
                stats.notes = "Остановлено по лимиту раскрытых состояний."
                break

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
                stats.notes = "Решение найдено. Алгоритм жадный, оптимальность не гарантируется."
                return path, stats

            for nxt, move, _ in Puzzle15.neighbors(state):
                stats.generated += 1
                if nxt in seen:
                    stats.pruned += 1
                    continue
                seen.add(nxt)
                parent[nxt] = (state, move)
                depth[nxt] = depth[state] + 1
                counter += 1
                heapq.heappush(heap, (Puzzle15.manhattan(nxt), counter, nxt))

        stats.elapsed = time.perf_counter() - t0
        if not stats.notes:
            stats.notes = "Решение не найдено."
        return None, stats

    @staticmethod
    def bfs(
        start: State,
        max_nodes: Optional[int] = 300_000,
    ) -> Tuple[Optional[List[State]], SearchStats]:
        """Поиск в ширину.

        Находит минимальное число ходов, но требует много памяти.
        Поэтому в GUI есть лимит раскрытых состояний.
        """
        t0 = time.perf_counter()
        stats = SearchStats(algorithm="BFS", generated=1, max_frontier=1)

        if not Puzzle15.is_solvable(start):
            stats.elapsed = time.perf_counter() - t0
            stats.notes = "Расстановка нерешаема."
            return None, stats

        queue: Deque[State] = deque([start])
        parent: Dict[State, Tuple[Optional[State], str]] = {start: (None, "")}
        depth: Dict[State, int] = {start: 0}

        while queue:
            if max_nodes is not None and stats.expanded >= max_nodes:
                stats.completed = False
                stats.notes = "Остановлено по лимиту раскрытых состояний."
                break

            stats.max_frontier = max(stats.max_frontier, len(queue))
            state = queue.popleft()
            stats.expanded += 1
            stats.max_depth = max(stats.max_depth, depth[state])

            if state == Puzzle15.goal:
                path = Puzzle15.reconstruct(parent, state)
                stats.found = True
                stats.total_solutions = 1
                stats.solution_length = len(path) - 1
                stats.elapsed = time.perf_counter() - t0
                stats.notes = "Найдено оптимальное решение BFS."
                return path, stats

            for nxt, move, _ in Puzzle15.neighbors(state):
                stats.generated += 1
                if nxt in parent:
                    stats.pruned += 1
                    continue
                parent[nxt] = (state, move)
                depth[nxt] = depth[state] + 1
                queue.append(nxt)

        stats.elapsed = time.perf_counter() - t0
        if not stats.notes:
            stats.notes = "Очередь исчерпана, решение не найдено."
        return None, stats

    @staticmethod
    def ida_star(
        start: State,
        max_seconds: Optional[float] = 20.0,
    ) -> Tuple[Optional[List[State]], SearchStats]:
        """IDA*: итеративное углубление по f(n)=g(n)+h(n)."""
        t0 = time.perf_counter()
        stats = SearchStats(algorithm="IDA*", generated=1, max_frontier=1)

        if not Puzzle15.is_solvable(start):
            stats.elapsed = time.perf_counter() - t0
            stats.notes = "Расстановка нерешаема."
            return None, stats

        bound = Puzzle15.manhattan(start)
        path: List[State] = [start]
        path_set: Set[State] = {start}

        def search(g: int, prev_zero: Optional[int], bound_value: int) -> Tuple[bool, int]:
            if max_seconds is not None and time.perf_counter() - t0 >= max_seconds:
                stats.completed = False
                stats.notes = "Остановлено по лимиту времени."
                return False, math.inf

            state = path[-1]
            h = Puzzle15.manhattan(state)
            f = g + h
            if f > bound_value:
                stats.pruned += 1
                return False, f
            if state == Puzzle15.goal:
                return True, f

            stats.expanded += 1
            stats.max_depth = max(stats.max_depth, g)
            stats.max_frontier = max(stats.max_frontier, len(path))

            candidates = Puzzle15.neighbors(state, prev_zero)
            candidates.sort(key=lambda item: Puzzle15.manhattan(item[0]))

            minimum = math.inf
            for nxt, _, new_prev_zero in candidates:
                stats.generated += 1
                if nxt in path_set:
                    stats.pruned += 1
                    continue

                path.append(nxt)
                path_set.add(nxt)
                found, temp = search(g + 1, new_prev_zero, bound_value)
                if found:
                    return True, temp
                path_set.remove(nxt)
                path.pop()
                minimum = min(minimum, temp)

            return False, minimum

        while True:
            found, next_bound = search(0, None, bound)
            if found:
                stats.found = True
                stats.total_solutions = 1
                stats.solution_length = len(path) - 1
                stats.elapsed = time.perf_counter() - t0
                stats.notes = "Найдено оптимальное решение IDA*."
                return path.copy(), stats

            if next_bound == math.inf:
                stats.elapsed = time.perf_counter() - t0
                if not stats.notes:
                    stats.notes = "Решение не найдено."
                return None, stats

            bound = int(next_bound)

    @staticmethod
    def backjumping_dfs(
        start: State,
        max_depth: Optional[int] = 80,
        max_seconds: Optional[float] = 20.0,
    ) -> Tuple[Optional[List[State]], SearchStats]:
        """DFS с итеративным увеличением глубины и интеллектуальным отсечением.

        Если depth + Manhattan(state) > limit, то ветвь невозможно завершить
        за оставшееся число шагов, поэтому выполняется возврат без просмотра
        дочерних состояний.
        """
        t0 = time.perf_counter()
        stats = SearchStats(algorithm="Backjumping DFS", generated=1, max_frontier=1)

        if not Puzzle15.is_solvable(start):
            stats.elapsed = time.perf_counter() - t0
            stats.notes = "Расстановка нерешаема."
            return None, stats

        path: List[State] = [start]
        visited: Set[State] = {start}
        start_bound = Puzzle15.manhattan(start)
        final_depth = max_depth if max_depth is not None else 80

        def dfs(limit: int, prev_zero: Optional[int]) -> bool:
            if max_seconds is not None and time.perf_counter() - t0 >= max_seconds:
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

            if depth + h > limit:
                stats.pruned += 1
                return False

            stats.expanded += 1
            candidates = Puzzle15.neighbors(state, prev_zero)
            candidates.sort(key=lambda item: Puzzle15.manhattan(item[0]))

            for nxt, _, new_prev_zero in candidates:
                stats.generated += 1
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

        for limit in range(start_bound, final_depth + 1):
            path[:] = [start]
            visited.clear()
            visited.add(start)

            if dfs(limit, None):
                stats.found = True
                stats.total_solutions = 1
                stats.solution_length = len(path) - 1
                stats.elapsed = time.perf_counter() - t0
                stats.notes = "Решение найдено DFS с интеллектуальным отсечением."
                return path.copy(), stats

            if not stats.completed:
                break

        stats.elapsed = time.perf_counter() - t0
        if not stats.notes:
            stats.completed = False
            stats.notes = f"Решение не найдено до глубины {final_depth}."
        return None, stats

    @staticmethod
    def random_state(scramble_moves: int = 12, seed: Optional[int] = None) -> State:
        rng = random.Random(seed)
        state = Puzzle15.goal
        prev_zero: Optional[int] = None

        for _ in range(max(0, scramble_moves)):
            candidates = Puzzle15.neighbors(state, prev_zero)
            state, _, prev_zero = rng.choice(candidates)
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
        self.randomize_moves = tk.BooleanVar(value=False)
        self.search_mode = tk.StringVar(value="first")
        self.algorithm = tk.StringVar(value="Backtracking")
        self.click_mode = tk.StringVar(value="start")

        self.start: Optional[Cell] = None
        self.finish: Optional[Cell] = None
        self.blocked: Set[Cell] = set()
        self.solution: List[Cell] = []
        self.solutions: List[List[Cell]] = []
        self.solution_index = 0
        self.cell_size = 44

        self._build()

    def _build(self) -> None:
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
            text="Случайный порядок ходов\n(для отчёта лучше выключить)",
            variable=self.randomize_moves,
        ).pack(anchor="w", pady=(8, 0))

        ttk.Label(controls, text="Режим поиска:").pack(anchor="w", pady=(8, 0))
        ttk.Radiobutton(controls, text="Первое решение", value="first", variable=self.search_mode).pack(anchor="w")
        ttk.Radiobutton(controls, text="Все решения", value="all", variable=self.search_mode).pack(anchor="w")

        ttk.Label(controls, text="Клик задаёт:").pack(anchor="w", pady=(8, 0))
        ttk.Radiobutton(controls, text="Старт", value="start", variable=self.click_mode).pack(anchor="w")
        ttk.Radiobutton(controls, text="Финиш", value="finish", variable=self.click_mode).pack(anchor="w")
        ttk.Radiobutton(controls, text="Стена / свободно", value="block", variable=self.click_mode).pack(anchor="w")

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
        ttk.Button(controls, text="Запустить", command=self.solve).pack(fill=tk.X, pady=2)
        ttk.Button(controls, text="Предыдущее решение", command=self.prev_solution).pack(fill=tk.X, pady=2)
        ttk.Button(controls, text="Следующее решение", command=self.next_solution).pack(fill=tk.X, pady=2)
        ttk.Button(controls, text="Очистить путь", command=self.clear_solution).pack(fill=tk.X, pady=2)

        self.info = tk.Text(controls, width=44, height=18)
        self.info.pack(pady=(8, 0))

        self.canvas = tk.Canvas(self, bg="white")
        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=8, pady=8)
        self.canvas.bind("<Button-1>", self.on_click)
        self.reset_grid()

    def reset_grid(self) -> None:
        self.start = None
        self.finish = None
        self.blocked.clear()
        self.clear_solution()

    def clear_solution(self) -> None:
        self.solution.clear()
        self.solutions.clear()
        self.solution_index = 0
        self.draw()

    def draw(self) -> None:
        self.canvas.delete("all")
        rows, cols = self.rows.get(), self.cols.get()
        index_by_cell = {cell: i for i, cell in enumerate(self.solution)}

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
                if cell in index_by_cell:
                    color = "#9ecae1"
                if cell == self.start:
                    color = "#39b54a"
                if cell == self.finish:
                    color = "#e74c3c"

                self.canvas.create_rectangle(x1, y1, x2, y2, fill=color, outline="gray")
                if cell in index_by_cell:
                    self.canvas.create_text(
                        (x1 + x2) / 2,
                        (y1 + y2) / 2,
                        text=str(index_by_cell[cell]),
                        font=("Arial", 7),
                    )

        self.canvas.config(scrollregion=(0, 0, cols * self.cell_size, rows * self.cell_size))

    def on_click(self, event) -> None:
        r = event.y // self.cell_size
        c = event.x // self.cell_size
        if not (0 <= r < self.rows.get() and 0 <= c < self.cols.get()):
            return

        cell = (r, c)
        mode = self.click_mode.get()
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
        self.clear_solution()

    def parse_time_limit(self) -> Optional[float]:
        value = self.time_limit.get().strip()
        if not value:
            return None
        try:
            result = float(value)
            return result if result > 0 else None
        except ValueError:
            messagebox.showwarning("Некорректный лимит", "Введите число секунд или оставьте поле пустым.")
            return None

    def solve(self) -> None:
        if self.start is None or self.finish is None:
            messagebox.showwarning("Нет данных", "Задайте стартовую и финишную клетки.")
            return

        solver = HamiltonianSolver(
            rows=self.rows.get(),
            cols=self.cols.get(),
            start=self.start,
            finish=self.finish,
            blocked=set(self.blocked),
            time_limit=self.parse_time_limit(),
            randomize_moves=self.randomize_moves.get(),
        )
        stop_after_first = self.search_mode.get() == "first"
        self.solutions, stats = solver.solve_all(
            self.algorithm.get(),
            stop_after_first=stop_after_first,
            max_solutions_to_store=200,
        )
        self.solution_index = 0
        self.solution = self.solutions[0] if self.solutions else []
        self.draw()

        self.info.delete("1.0", tk.END)
        self.info.insert(tk.END, stats.as_text())
        if self.solutions:
            self.info.insert(tk.END, f"\nПоказано решение 1 из {len(self.solutions)} сохранённых.")

    def show_solution(self, index: int) -> None:
        if not self.solutions:
            return
        self.solution_index = index % len(self.solutions)
        self.solution = self.solutions[self.solution_index]
        self.draw()
        self.info.insert(tk.END, f"\nПоказано решение {self.solution_index + 1} из {len(self.solutions)} сохранённых.")

    def next_solution(self) -> None:
        self.show_solution(self.solution_index + 1)

    def prev_solution(self) -> None:
        self.show_solution(self.solution_index - 1)


class PuzzleFrame(ttk.Frame):
    def __init__(self, parent):
        super().__init__(parent)

        self.state: State = Puzzle15.goal
        self.solution: List[State] = []
        self.algorithm = tk.StringVar(value="IDA*")
        self.scramble = tk.IntVar(value=12)
        self.limit = tk.StringVar(value="300000")
        self.selected_index: Optional[int] = None
        self._build()

    def _build(self) -> None:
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

        ttk.Label(controls, text="Ходов перемешивания:").pack(anchor="w", pady=(8, 0))
        ttk.Entry(controls, textvariable=self.scramble, width=10).pack(anchor="w")

        ttk.Label(controls, text="Лимит узлов для BFS/Greedy:").pack(anchor="w", pady=(8, 0))
        ttk.Entry(controls, textvariable=self.limit, width=12).pack(anchor="w")

        ttk.Button(controls, text="Случайная", command=self.randomize).pack(fill=tk.X, pady=(12, 2))
        ttk.Button(controls, text="Эталон", command=self.set_goal).pack(fill=tk.X, pady=2)
        ttk.Button(controls, text="Решить", command=self.solve).pack(fill=tk.X, pady=2)
        ttk.Button(controls, text="Показать начало", command=self.show_start).pack(fill=tk.X, pady=2)
        ttk.Button(controls, text="Показать результат", command=self.show_finish).pack(fill=tk.X, pady=2)

        self.info = tk.Text(controls, width=44, height=18)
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

    def draw(self) -> None:
        for i, value in enumerate(self.state):
            btn = self.buttons[i]
            btn.config(text="" if value == 0 else str(value), bg="#dddddd" if value == 0 else "#f5f5f5")
            if self.selected_index == i:
                btn.config(bg="#b3d9ff")

    def tile_click(self, idx: int) -> None:
        if self.selected_index is None:
            self.selected_index = idx
        else:
            arr = list(self.state)
            arr[self.selected_index], arr[idx] = arr[idx], arr[self.selected_index]
            self.state = tuple(arr)
            self.selected_index = None
            self.solution.clear()
        self.draw()

    def randomize(self) -> None:
        self.state = Puzzle15.random_state(self.scramble.get())
        self.solution.clear()
        self.selected_index = None
        self.draw()

    def set_goal(self) -> None:
        self.state = Puzzle15.goal
        self.solution.clear()
        self.selected_index = None
        self.draw()

    def parse_node_limit(self) -> Optional[int]:
        value = self.limit.get().strip()
        if not value:
            return None
        try:
            parsed = int(value)
            return parsed if parsed > 0 else None
        except ValueError:
            messagebox.showwarning("Некорректный лимит", "Введите целое число или оставьте поле пустым.")
            return 300_000

    def solve(self) -> None:
        alg = self.algorithm.get()
        node_limit = self.parse_node_limit()

        if alg == "Greedy Manhattan":
            solution, stats = Puzzle15.greedy_manhattan(self.state, max_nodes=node_limit)
        elif alg == "BFS":
            solution, stats = Puzzle15.bfs(self.state, max_nodes=node_limit)
        elif alg == "IDA*":
            solution, stats = Puzzle15.ida_star(self.state, max_seconds=20.0)
        else:
            solution, stats = Puzzle15.backjumping_dfs(self.state, max_depth=80, max_seconds=20.0)

        self.solution = solution or []
        if self.solution:
            self.state = self.solution[-1]
        self.draw()

        self.info.delete("1.0", tk.END)
        self.info.insert(tk.END, stats.as_text())
        self.info.insert(tk.END, f"\nМанхэттенское расстояние текущего поля: {Puzzle15.manhattan(self.state)}")

    def show_start(self) -> None:
        if self.solution:
            self.state = self.solution[0]
            self.draw()

    def show_finish(self) -> None:
        if self.solution:
            self.state = self.solution[-1]
            self.draw()


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("ЛР 4: отсечения и эвристики")
        self.geometry("1120x680")

        notebook = ttk.Notebook(self)
        notebook.pack(fill=tk.BOTH, expand=True)
        notebook.add(HamiltonianFrame(notebook), text="Гамильтонов путь")
        notebook.add(PuzzleFrame(notebook), text="Пятнашки")


if __name__ == "__main__":
    App().mainloop()
