p = "src/sweep_width.py"
s = open(p, encoding="utf-8").read()
anchor = """                  f"{f(row['GPU']):>10}{f(row['NPU']):>10}{winner:>8}")\n"""
add = """        with open(os.path.join(a.out_dir, "sweep.json"), "w") as fo:\n            json.dump(res, fo, indent=2)\n"""
assert s.count(anchor) == 1, "anchor not found"
open(p, "w", encoding="utf-8").write(s.replace(anchor, anchor + add))
print("patched")