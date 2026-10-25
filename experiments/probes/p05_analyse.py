"""J1 summary: coverage of stopped objects, false protection and protection-caused FP per policy."""
import json
import pathlib

RES = pathlib.Path(__file__).resolve().parents[1] / "results" / "p05"
CONFIGS = ("real", "noexpiry", "nomotionreq", "both", "oracle")
data = {c: json.loads((RES / f"{c}.json").read_text()) for c in CONFIGS if (RES / f"{c}.json").exists()}
videos = sorted(next(iter(data.values())))
lines = ["coverage = stopped-object pixels (fg age >= 3 s) inside protection; "
         "lock-in = protection-caused FP / all FP; false prot. = protected static pixels per frame-pixel of protection"]
lines.append(f"{'video':16s}" + "".join(f"{c:>26s}" for c in data))
for v in videos:
    row = f"{v:16s}"
    for c, d in data.items():
        a = d.get(v)
        if a is None:
            row += f"{'-':>26s}"
            continue
        cov = a["covered"] / max(a["old_fg"], 1)
        lock = a["lockin_fp"] / max(a["fp_total"], 1)
        fprot = a["false_protected"] / max(a["protected"], 1)
        row += f"   cov {cov:.2f} lock {lock:.2f} fp {fprot:.2f}"
    lines.append(row)
pooled = f"{'pooled':16s}"
for c, d in data.items():
    s = {k: sum(a[k] for a in d.values()) for k in next(iter(d.values()))}
    pooled += (f"   cov {s['covered'] / max(s['old_fg'], 1):.2f} lock {s['lockin_fp'] / max(s['fp_total'], 1):.2f}"
               f" fp {s['false_protected'] / max(s['protected'], 1):.2f}")
lines.append(pooled)
text = "\n".join(lines)
(RES / "analysis.txt").write_text(text + "\n")
print(text)
