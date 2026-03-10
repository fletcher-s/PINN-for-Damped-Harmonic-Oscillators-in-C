import csv
import math
import os

#  Read results.csv 
if not os.path.exists("results.csv"):
    print("results.csv not found. Run pinn_dho.exe first.")
    exit(1)

t, pinn, exact, error = [], [], [], []
with open("results.csv") as f:
    reader = csv.DictReader(f)
    for row in reader:
        t.append(float(row["t"]))
        pinn.append(float(row["pinn"]))
        exact.append(float(row["exact"]))
        error.append(float(row["error"]))

# plotting with matplotlib, fallback to ASCII if not available
try:
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec

    fig = plt.figure(figsize=(10, 7))
    fig.suptitle("PINN vs Exact Solution — Damped Harmonic Oscillator",
                 fontsize=13, fontweight="bold")

    gs = gridspec.GridSpec(2, 1, height_ratios=[3, 1], hspace=0.35)

    # Top panel: solutions
    ax1 = fig.add_subplot(gs[0])
    ax1.plot(t, exact, color="#2563eb", linewidth=2,   label="Exact solution")
    ax1.plot(t, pinn,  color="#dc2626", linewidth=1.5,
             linestyle="--", label="PINN prediction")
    ax1.set_ylabel("x(t)")
    ax1.set_title("Displacement")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.axhline(0, color="black", linewidth=0.5)

    # Bottom panel: absolute error
    ax2 = fig.add_subplot(gs[1])
    ax2.fill_between(t, error, alpha=0.4, color="#f59e0b")
    ax2.plot(t, error, color="#f59e0b", linewidth=1.2)
    ax2.set_xlabel("t  (seconds)")
    ax2.set_ylabel("|Error|")
    ax2.set_title("Absolute Error")
    ax2.grid(True, alpha=0.3)

    plt.savefig("pinn_results.png", dpi=150, bbox_inches="tight")
    print("Plot saved to pinn_results.png")
    plt.show()

except ImportError:
    #  ASCII fallback if matplotlib not installed 
    print("\nmatplotlib not found — showing ASCII plot instead.")
    print("Install with:  pip install matplotlib\n")

    width  = 60
    height = 20
    t_min, t_max   = t[0], t[-1]
    y_min = min(min(pinn), min(exact)) - 0.1
    y_max = max(max(pinn), max(exact)) + 0.1

    grid = [[" "] * width for _ in range(height)]

    def to_col(tv): return int((tv - t_min) / (t_max - t_min) * (width  - 1))
    def to_row(yv): return int((y_max - yv) / (y_max - y_min) * (height - 1))

    for i in range(len(t)):
        c = to_col(t[i])
        re = to_row(exact[i])
        rp = to_row(pinn[i])
        if 0 <= re < height: grid[re][c] = "-"
        if 0 <= rp < height: grid[rp][c] = "*"

    print("  x(t)  [- exact]  [* PINN]")
    print(" " + "+" + "-" * width + "+")
    for row_i, row in enumerate(grid):
        y_val = y_max - row_i * (y_max - y_min) / (height - 1)
        print(f"{y_val:+.2f}|{''.join(row)}|")
    print(" " + "+" + "-" * width + "+")
    print("  t=0" + " " * (width - 8) + f"t={t_max:.1f}")
    print(f"\n  Max error: {max(error):.4e}")