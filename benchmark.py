from pathlib import Path
from timeit import repeat
from statistics import median
import ast, os, tempfile, sys
root = Path(__file__).resolve().parent
sys.path.insert(0, str(root))

# Load only the production function, without model or web-server initialization.
from typing import List, Tuple, Dict
source = ast.parse((root / "bot.py").read_text(encoding="utf-8"))
node = next(n for n in source.body if isinstance(n, ast.FunctionDef) and n.name == "combine_model_and_mc")
exec(compile(ast.Module(body=[node], type_ignores=[]), "bot.py", "exec"))
def choose(score):
    return combine_model_and_mc([3], 0.9, [([3], .9), ([7], .1)], {(3,): .4, (7,): score}, [[3], [7]])
def run():
    return choose(.85)
assert choose(.45) == [3] and run() == [7]
print("Model preference    3  (0.90)")
print("MC 0.40 vs 0.45     keep 3")
print("MC 0.40 vs 0.85     switch to 7")

samples = repeat(run, number=20000, repeat=7)
print(f"Median of 7 batches {median(samples)*1e6/20000:.3f} us/op")

