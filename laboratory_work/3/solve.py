import tkinter as tk
from tkinter import ttk
import random
import time

# ---------------- LINKED LIST ----------------
class ListNode:
    def __init__(self, val):
        self.val = val
        self.next = None


def create_sorted_list(n):
    values = sorted([random.randint(0, 1000) for _ in range(n)])
    head = ListNode(values[0])
    cur = head
    for v in values[1:]:
        cur.next = ListNode(v)
        cur = cur.next
    return head, values

# ---------------- TREE NODE ----------------
class TreeNode:
    def __init__(self, val):
        self.val = val
        self.left = None
        self.right = None

# ---------------- BST ----------------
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
class AVLNode:
    def __init__(self, val):
        self.val = val
        self.left = None
        self.right = None
        self.height = 1


def height(n): return n.height if n else 0
def update(n): n.height = 1 + max(height(n.left), height(n.right))
def bf(n): return height(n.left) - height(n.right)

def rot_r(y):
    x = y.left
    y.left = x.right
    x.right = y
    update(y); update(x)
    return x


def rot_l(x):
    y = x.right
    x.right = y.left
    y.left = x
    update(x); update(y)
    return y


def avl_insert(root, k):
    if not root: return AVLNode(k)
    if k < root.val: root.left = avl_insert(root.left, k)
    else: root.right = avl_insert(root.right, k)

    update(root)
    b = bf(root)

    if b > 1 and k < root.left.val: return rot_r(root)
    if b < -1 and k > root.right.val: return rot_l(root)
    if b > 1 and k > root.left.val:
        root.left = rot_l(root.left)
        return rot_r(root)
    if b < -1 and k < root.right.val:
        root.right = rot_r(root.right)
        return rot_l(root)

    return root


def build_avl(head):
    root = None
    while head:
        root = avl_insert(root, head.val)
        head = head.next
    return root

# ---------------- RED-BLACK ----------------
RED, BLACK = 0, 1

class RBNode:
    def __init__(self, val, color=RED):
        self.val = val
        self.left = None
        self.right = None
        self.parent = None
        self.color = color


def rb_insert(root, key):
    def bst_insert(r, node):
        if not r: return node
        if node.val < r.val:
            r.left = bst_insert(r.left, node)
            r.left.parent = r
        else:
            r.right = bst_insert(r.right, node)
            r.right.parent = r
        return r

    def rotate_left(root, x):
        y = x.right
        x.right = y.left
        if y.left: y.left.parent = x
        y.parent = x.parent
        if not x.parent: root = y
        elif x == x.parent.left: x.parent.left = y
        else: x.parent.right = y
        y.left = x
        x.parent = y
        return root

    def rotate_right(root, x):
        y = x.left
        x.left = y.right
        if y.right: y.right.parent = x
        y.parent = x.parent
        if not x.parent: root = y
        elif x == x.parent.right: x.parent.right = y
        else: x.parent.left = y
        y.right = x
        x.parent = y
        return root

    def fix(root, node):
        while node != root and node.parent.color == RED:
            p = node.parent
            g = p.parent
            if p == g.left:
                u = g.right
                if u and u.color == RED:
                    p.color = u.color = BLACK
                    g.color = RED
                    node = g
                else:
                    if node == p.right:
                        node = p
                        root = rotate_left(root, node)
                    p.color = BLACK
                    g.color = RED
                    root = rotate_right(root, g)
            else:
                u = g.left
                if u and u.color == RED:
                    p.color = u.color = BLACK
                    g.color = RED
                    node = g
                else:
                    if node == p.left:
                        node = p
                        root = rotate_right(root, node)
                    p.color = BLACK
                    g.color = RED
                    root = rotate_left(root, g)
        root.color = BLACK
        return root

    node = RBNode(key)
    root = bst_insert(root, node)
    return fix(root, node)


def build_rb(head):
    root = None
    while head:
        root = rb_insert(root, head.val)
        head = head.next
    return root

# ---------------- LCA ----------------
def lca_preprocess(root):
    parent = {}
    depth = {}

    def dfs(node, p, d):
        if not node: return
        parent[node] = p
        depth[node] = d
        dfs(node.left, node, d+1)
        dfs(node.right, node, d+1)

    dfs(root, None, 0)
    return parent, depth


def find_lca(a, b, parent, depth):
    while depth[a] > depth[b]:
        a = parent[a]
    while depth[b] > depth[a]:
        b = parent[b]
    while a != b:
        a = parent[a]
        b = parent[b]
    return a

# ---------------- HEIGHT ----------------
def get_height(node):
    if not node:
        return 0
    return 1 + max(get_height(node.left), get_height(node.right))

# ---------------- DRAW ----------------
def draw(canvas, node, x, y, dx, highlight=None, lca=None):
    if not node:
        return

    # 🔥 фиксированные границы — ключ к стабильности
    dx = max(40, dx * 0.7)

    if node.left:
        canvas.create_line(x, y, x - dx, y + 80, width=2, fill="black")
        draw(canvas, node.left, x - dx, y + 80, dx, highlight, lca)

    if node.right:
        canvas.create_line(x, y, x + dx, y + 80, width=2, fill="black")
        draw(canvas, node.right, x + dx, y + 80, dx, highlight, lca)

    color = "lightblue"
    if highlight and node in highlight:
        color = "yellow"
    if lca and node == lca:
        color = "red"

    canvas.create_oval(x - 15, y - 15, x + 15, y + 15, fill=color, outline="black")
    canvas.create_text(x, y, text=str(node.val))

# ---------------- GUI ----------------
class App:
    def __init__(self, root):
        self.root = root
        self.root.title("Tree Visualizer FULL")

        self.list_label = ttk.Label(root)
        self.list_label.pack()

        self.size = tk.IntVar(value=10)
        self.alg = tk.StringVar(value="Recursive")

        frame = ttk.Frame(root)
        frame.pack()

        ttk.Entry(frame, textvariable=self.size, width=10).grid(row=0, column=0)
        ttk.Combobox(frame, textvariable=self.alg, state="readonly",
                     values=["Recursive", "AVL", "Red-Black", "LCA"]).grid(row=0, column=1)
        ttk.Button(frame, text="Run", command=self.run).grid(row=0, column=2)

        container = ttk.Frame(root)
        container.pack(fill="both", expand=True)

        self.canvas = tk.Canvas(container, bg="white")
        self.canvas.pack(fill="both", expand=True)

        self.info = ttk.Label(root)
        self.info.pack()

    def get_all_nodes(self, root):
        res = []
        def dfs(n):
            if not n: return
            res.append(n)
            dfs(n.left)
            dfs(n.right)
        dfs(root)
        return res

    def run(self):
        self.canvas.delete("all")
        head, arr = create_sorted_list(self.size.get())
        self.list_label.config(text="List: " + ", ".join(map(str, arr)))

        start = time.time()

        highlight = None
        lca_node = None

        if self.alg.get() == "Recursive":
            tree = sorted_list_to_bst(head)

        elif self.alg.get() == "AVL":
            tree = build_avl(head)

        elif self.alg.get() == "Red-Black":
            tree = build_rb(head)

        else:  # LCA
            tree = sorted_list_to_bst(head)
            parent, depth = lca_preprocess(tree)

            nodes = self.get_all_nodes(tree)
            a, b = random.sample(nodes, 2)
            highlight = {a, b}
            lca_node = find_lca(a, b, parent, depth)

        end = time.time()

        # 🔥 ФИКС: нормальный размер, без взрыва экспоненты
        canvas_width = 2000
        canvas_height = max(800, get_height(tree) * 100)

        self.canvas.config(scrollregion=(0, 0, canvas_width, canvas_height))

        # 🔥 ФИКС: стабильный стартовый dx
        draw(self.canvas, tree, canvas_width // 2, 40, 300, highlight, lca_node)

        self.info.config(text=f"Time: {round(end-start, 6)} sec")


# ---------------- RUN ----------------
if __name__ == "__main__":
    root = tk.Tk()
    root.geometry("1000x700")
    app = App(root)
    root.mainloop()