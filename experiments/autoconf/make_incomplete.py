#!/usr/bin/env python3
"""test/gen_incomplete.py with room for deep (caterpillar-like) gene trees.

Same arguments as test/gen_incomplete.py; it only raises the recursion limit
and runs the pruner on a thread with a large stack.
"""
import os
import sys
import threading

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "test"))
import gen_incomplete  # noqa: E402

sys.setrecursionlimit(1_000_000)
threading.stack_size(512 * 1024 * 1024)
t = threading.Thread(target=gen_incomplete.main)
t.start()
t.join()
