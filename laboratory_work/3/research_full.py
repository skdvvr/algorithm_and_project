import random
import time
import math
import statistics
import bisect
import matplotlib.pyplot as plt

# ---------------- LINKED LIST ----------------
class ListNode:
    def __init__(self, val):
        self.val = val
        self.next = None


def rebuild(values):
    if not values:
        return None
    head = ListNode(values[0])
    cur = head
    for v in values[1:]:
        cur.next = ListNode(v)
        cur = cur.next
    return head


# ---------------- TREE NODES ----------------
class TreeNode:
    def __init__(self, val):
        self.val = val
        self.left = None
        self.right = None


class AVLNode:
    def __init__(self, val):
        self.val = val
        self.left = None
        self.right = None
        self.height = 1


RED, BLACK = 0, 1

class RBNode:
    def __init__(self, val, color=RED):
        self.val = val
        self.left = None
        self.right = None
        self.parent = None
        self.color = color


# ---------------- BST FROM SORTED LIST ----------------
def find_middle(head):
    slow, fast = head, head
    prev = None

    while fast and fast.next:
        prev = slow
        slow = slow.next
        fast = fast.next.next

    if prev:
        prev.next = None

    return slow, head


def sorted_list_to_bst(head):
    if not head:
        return None
    if not head.next:
        return TreeNode(head.val)

    mid, left = find_middle(head)

    root = TreeNode(mid.val)
    root.left = sorted_list_to_bst(left if mid != left else None)
    root.right = sorted_list_to_bst(mid.next)
    return root


# ---------------- AVL ----------------
def avl_height(n):
    return n.height if n else 0


def avl_update(n):
    n.height = 1 + max(avl_height(n.left), avl_height(n.right))


def avl_bf(n):
    return avl_height(n.left) - avl_height(n.right)


def avl_rot_r(y):
    x = y.left
    t2 = x.right
    x.right = y
    y.left = t2
    avl_update(y)
    avl_update(x)
    return x


def avl_rot_l(x):
    y = x.right
    t2 = y.left
    y.left = x
    x.right = t2
    avl_update(x)
    avl_update(y)
    return y


def avl_insert(root, k):
    if not root:
        return AVLNode(k)

    if k < root.val:
        root.left = avl_insert(root.left, k)
    else:
        root.right = avl_insert(root.right, k)

    avl_update(root)
    balance = avl_bf(root)

    # LL
    if balance > 1 and k < root.left.val:
        return avl_rot_r(root)

    # RR
    if balance < -1 and k > root.right.val:
        return avl_rot_l(root)

    # LR
    if balance > 1 and k > root.left.val:
        root.left = avl_rot_l(root.left)
        return avl_rot_r(root)

    # RL
    if balance < -1 and k < root.right.val:
        root.right = avl_rot_r(root.right)
        return avl_rot_l(root)

    return root


def build_avl(head):
    root = None
    while head:
        root = avl_insert(root, head.val)
        head = head.next
    return root


# ---------------- RED-BLACK ----------------
def rb_rotate_left(root, x):
    y = x.right
    x.right = y.left
    if y.left:
        y.left.parent = x

    y.parent = x.parent
    if not x.parent:
        root = y
    elif x == x.parent.left:
        x.parent.left = y
    else:
        x.parent.right = y

    y.left = x
    x.parent = y
    return root


def rb_rotate_right(root, x):
    y = x.left
    x.left = y.right
    if y.right:
        y.right.parent = x

    y.parent = x.parent
    if not x.parent:
        root = y
    elif x == x.parent.right:
        x.parent.right = y
    else:
        x.parent.left = y

    y.right = x
    x.parent = y
    return root


def rb_fix_insert(root, node):
    while node != root and node.parent and node.parent.color == RED:
        p = node.parent
        g = p.parent

        if p == g.left:
            u = g.right
            if u and u.color == RED:
                p.color = BLACK
                u.color = BLACK
                g.color = RED
                node = g
            else:
                if node == p.right:
                    node = p
                    root = rb_rotate_left(root, node)
                p.color = BLACK
                g.color = RED
                root = rb_rotate_right(root, g)
        else:
            u = g.left
            if u and u.color == RED:
                p.color = BLACK
                u.color = BLACK
                g.color = RED
                node = g
            else:
                if node == p.left:
                    node = p
                    root = rb_rotate_right(root, node)
                p.color = BLACK
                g.color = RED
                root = rb_rotate_left(root, g)

    root.color = BLACK
    return root


def rb_insert(root, key):
    node = RBNode(key)

    if not root:
        node.color = BLACK
        return node

    parent = None
    cur = root
    while cur:
        parent = cur
        if node.val < cur.val:
            cur = cur.left
        else:
            cur = cur.right

    node.parent = parent
    if node.val < parent.val:
        parent.left = node
    else:
        parent.right = node

    return rb_fix_insert(root, node)


def build_rb(head):
    root = None
    while head:
        root = rb_insert(root, head.val)
        head = head.next
    return root


# ---------------- BST + LCA PREPROCESSING ----------------
def lca_preprocess(root):
    parent = {}
    depth = {}

    def dfs(node, p, d):
        if not node:
            return
        parent[node] = p
        depth[node] = d
        dfs(node.left, node, d + 1)
        dfs(node.right, node, d + 1)

    dfs(root, None, 0)
    return parent, depth


def lca_query(u, v, parent, depth):
    while depth[u] > depth[v]:
        u = parent[u]
    while depth[v] > depth[u]:
        v = parent[v]
    while u != v:
        u = parent[u]
        v = parent[v]
    return u


def build_bst_lca(head):
    tree = sorted_list_to_bst(head)
    parent, depth = lca_preprocess(tree)
    return {
        "tree": tree,
        "parent": parent,
        "depth": depth
    }


# ---------------- HELPERS ----------------
def unwrap_tree(obj):
    if isinstance(obj, dict) and "tree" in obj:
        return obj["tree"]
    return obj


def count_nodes(node):
    if not node:
        return 0
    return 1 + count_nodes(node.left) + count_nodes(node.right)


def get_height(node):
    if not node:
        return 0
    return 1 + max(get_height(node.left), get_height(node.right))


def ideal_height(n):
    return math.ceil(math.log2(n + 1)) if n > 0 else 0


def avg_depth(root):
    total = 0
    count = 0

    def dfs(node, d):
        nonlocal total, count
        if not node:
            return
        total += d
        count += 1
        dfs(node.left, d + 1)
        dfs(node.right, d + 1)

    dfs(root, 0)
    return total / count if count else 0.0


def subtree_sizes_and_imbalances(root):
    root_imbalance = 0
    imbalances = []

    def dfs(node, is_root=False):
        nonlocal root_imbalance
        if not node:
            return 0
        left_size = dfs(node.left)
        right_size = dfs(node.right)
        imbalance = abs(left_size - right_size)
        imbalances.append(imbalance)
        if is_root:
            root_imbalance = imbalance
        return 1 + left_size + right_size

    total_size = dfs(root, is_root=True)
    avg_imb = sum(imbalances) / len(imbalances) if imbalances else 0.0
    return total_size, root_imbalance, avg_imb


def root_rank_error(root, values):
    if not root or not values:
        return 0

    rank = bisect.bisect_left(values, root.val)
    n = len(values)

    if n % 2 == 1:
        median_rank = n // 2
        return abs(rank - median_rank)
    else:
        left_mid = n // 2 - 1
        right_mid = n // 2
        return min(abs(rank - left_mid), abs(rank - right_mid))


def collect_nodes(root):
    nodes = []

    def dfs(node):
        if not node:
            return
        nodes.append(node)
        dfs(node.left)
        dfs(node.right)

    dfs(root)
    return nodes


# ---------------- TIME MEASURE ----------------
def measure_build(func, values, repeats=30):
    samples = []
    for _ in range(repeats):
        head = rebuild(values)
        t0 = time.perf_counter_ns()
        func(head)
        t1 = time.perf_counter_ns()
        samples.append(t1 - t0)
    return statistics.median(samples) / 1e6  # ms


def measure_tree_metrics(build_func, values):
    built = build_func(rebuild(values))
    tree = unwrap_tree(built)

    h = get_height(tree)
    n = count_nodes(tree)
    _, root_imb, avg_imb = subtree_sizes_and_imbalances(tree)

    return {
        "height": h,
        "height_ratio": h / ideal_height(n) if n > 0 else 0.0,
        "avg_depth": avg_depth(tree),
        "median_rank_error": root_rank_error(tree, values),
        "root_split_imbalance": root_imb,
        "avg_split_imbalance": avg_imb
    }


def measure_lca_queries(preprocessed_obj, queries_count=5000):
    tree = preprocessed_obj["tree"]
    parent = preprocessed_obj["parent"]
    depth = preprocessed_obj["depth"]

    nodes = collect_nodes(tree)
    if len(nodes) < 2:
        return 0.0

    pairs = [random.sample(nodes, 2) for _ in range(queries_count)]

    t0 = time.perf_counter_ns()
    for u, v in pairs:
        lca_query(u, v, parent, depth)
    t1 = time.perf_counter_ns()

    return (t1 - t0) / queries_count / 1e6  # ms per query


# ---------------- EXPERIMENT ----------------
def run_experiment():
    sizes = [10, 50, 100, 200, 500, 1000]

    builders = {
        "BST": sorted_list_to_bst,
        "AVL": build_avl,
        "RB": build_rb,
        "BST_LCA": build_bst_lca
    }

    results = {
        name: {
            "build_time_ms": [],
            "height": [],
            "height_ratio": [],
            "avg_depth": [],
            "median_rank_error": [],
            "root_split_imbalance": [],
            "avg_split_imbalance": [],
        }
        for name in builders
    }

    lca_preprocess_time_ms = []
    lca_query_time_ms = []

    for n in sizes:
        values = sorted(random.sample(range(10 * n), n))

        for name, func in builders.items():
            build_time = measure_build(func, values, repeats=30)
            metrics = measure_tree_metrics(func, values)

            results[name]["build_time_ms"].append(build_time)
            results[name]["height"].append(metrics["height"])
            results[name]["height_ratio"].append(metrics["height_ratio"])
            results[name]["avg_depth"].append(metrics["avg_depth"])
            results[name]["median_rank_error"].append(metrics["median_rank_error"])
            results[name]["root_split_imbalance"].append(metrics["root_split_imbalance"])
            results[name]["avg_split_imbalance"].append(metrics["avg_split_imbalance"])

        preprocessed = build_bst_lca(rebuild(values))
        lca_query_ms = measure_lca_queries(preprocessed, queries_count=5000)
        lca_query_time_ms.append(lca_query_ms)
        lca_preprocess_time_ms.append(results["BST_LCA"]["build_time_ms"][-1])

    return sizes, results, lca_preprocess_time_ms, lca_query_time_ms


# ---------------- VISUAL STYLE ----------------
ALGO_ORDER = ["BST", "AVL", "RB", "BST_LCA"]

ALGO_STYLES = {
    "BST": {
        "color": "red",
        "marker": "o",
        "linestyle": "-",
        "linewidth": 3.0,
        "offset": -6
    },
    "AVL": {
        "color": "green",
        "marker": "s",
        "linestyle": "--",
        "linewidth": 2.4,
        "offset": -2
    },
    "RB": {
        "color": "purple",
        "marker": "^",
        "linestyle": "-.",
        "linewidth": 2.0,
        "offset": 2
    },
    "BST_LCA": {
        "color": "blue",
        "marker": "D",
        "linestyle": ":",
        "linewidth": 3.4,
        "offset": 6
    }
}


def plot_metric(sizes, results, metric_key, ylabel, title, logy=False):
    plt.figure(figsize=(9, 5.5))

    for algo in ALGO_ORDER:
        style = ALGO_STYLES[algo]
        shifted_x = [x + style["offset"] for x in sizes]

        plt.plot(
            shifted_x,
            results[algo][metric_key],
            color=style["color"],
            marker=style["marker"],
            linestyle=style["linestyle"],
            linewidth=style["linewidth"],
            markersize=7,
            label=algo
        )

    if logy:
        plt.yscale("log")

    plt.xlabel("Размер списка N")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.legend()


def plot_results(sizes, results, lca_preprocess_time_ms, lca_query_time_ms):
    plot_metric(
        sizes, results,
        "build_time_ms",
        "Время построения (мс)",
        "Время построения дерева",
        logy=True
    )

    plot_metric(
        sizes, results,
        "height",
        "Высота дерева",
        "Высота дерева"
    )

    plot_metric(
        sizes, results,
        "height_ratio",
        "height / ceil(log2(N+1))",
        "Нормированная высота"
    )

    plot_metric(
        sizes, results,
        "avg_depth",
        "Средняя глубина",
        "Средняя глубина узлов"
    )

    plot_metric(
        sizes, results,
        "median_rank_error",
        "Ошибка медианы по рангу",
        "Насколько корень близок к медиане"
    )

    plot_metric(
        sizes, results,
        "root_split_imbalance",
        "|size(left) - size(right)|",
        "Дисбаланс разбиения в корне"
    )

    plot_metric(
        sizes, results,
        "avg_split_imbalance",
        "Средний дисбаланс по узлам",
        "Средний дисбаланс разбиения"
    )

    plt.figure(figsize=(9, 5.5))
    plt.plot(
        [x - 2 for x in sizes],
        lca_preprocess_time_ms,
        color="blue",
        marker="D",
        linestyle="--",
        linewidth=3.0,
        markersize=7,
        label="LCA preprocessing"
    )
    plt.plot(
        [x + 2 for x in sizes],
        lca_query_time_ms,
        color="orange",
        marker="o",
        linestyle="-",
        linewidth=2.5,
        markersize=7,
        label="LCA avg query time"
    )
    plt.yscale("log")
    plt.xlabel("Размер списка N")
    plt.ylabel("Время (мс)")
    plt.title("LCA: препроцессинг и среднее время запроса")
    plt.grid(True, alpha=0.3)
    plt.legend()

    plt.show()


# ---------------- PRINT TABLE ----------------
def print_results(sizes, results, lca_preprocess_time_ms, lca_query_time_ms):
    for algo, data in results.items():
        print(f"\n{'=' * 70}")
        print(f"{algo}")
        print(f"{'=' * 70}")
        for i, n in enumerate(sizes):
            print(
                f"N={n:4d} | "
                f"build={data['build_time_ms'][i]:8.4f} ms | "
                f"h={data['height'][i]:3d} | "
                f"h_ratio={data['height_ratio'][i]:6.3f} | "
                f"avg_depth={data['avg_depth'][i]:8.3f} | "
                f"median_rank_err={data['median_rank_error'][i]:3d} | "
                f"root_imb={data['root_split_imbalance'][i]:3d} | "
                f"avg_imb={data['avg_split_imbalance'][i]:8.3f}"
            )

    print(f"\n{'=' * 70}")
    print("LCA ADDITIONAL METRICS")
    print(f"{'=' * 70}")
    for i, n in enumerate(sizes):
        print(
            f"N={n:4d} | "
            f"preprocess={lca_preprocess_time_ms[i]:8.4f} ms | "
            f"avg_query={lca_query_time_ms[i]:8.6f} ms"
        )


# ---------------- RUN ----------------
if __name__ == "__main__":
    sizes, results, lca_preprocess_time_ms, lca_query_time_ms = run_experiment()
    print_results(sizes, results, lca_preprocess_time_ms, lca_query_time_ms)
    plot_results(sizes, results, lca_preprocess_time_ms, lca_query_time_ms)