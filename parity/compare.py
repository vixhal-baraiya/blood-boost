"""Compares bloodboost with real XGBoost (`hist`, same settings) on the same data.

    blood build bloodboost.main -o bin/bloodboost
    parity/.venv/bin/python parity/compare.py [exact] [real] [speed]
    parity/.venv/bin/python parity/compare.py golden   # rewrites tests/golden_tests.blood

`exact`: features with at most 256 distinct values, where both see the same bins, so predictions
must agree to float rounding. `real`: held-out accuracy on real datasets, where the binning may
differ. `speed`: training time on seven data shapes and
several thread counts (add shape names to run only those). Exits 1 if a check fails.
"""

import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import xgboost as xgb

HERE = Path(__file__).parent
BIN = HERE.parent / "bin" / "bloodboost"
WORK = HERE / "work"
failed = False


def write_csv(path, x, y):
    names = [f"f{i}" for i in range(x.shape[1])]
    with open(path, "w") as f:
        f.write(",".join([*names, "y"]) + "\n")
        for row, label in zip(x, y):
            f.write(",".join("" if np.isnan(v) else repr(float(v)) for v in row) + f",{float(label)!r}\n")


def blood(tag, xtr, ytr, xte, yte, objective, rounds, base_score=None, **kw):
    tr, te, model, out = (WORK / f"{tag}{s}" for s in ("_train.csv", "_test.csv", ".json", ".txt"))
    write_csv(tr, xtr, ytr)
    write_csv(te, xte, yte)
    args = [BIN, "train", tr, "--label", "y", "--out", model, "--objective", objective, "--rounds", str(rounds)]
    for k, v in kw.items():
        args += ["--" + k.replace("_", "-"), str(v)]
    if base_score is not None:
        args += ["--base-score", str(base_score)]
    log = subprocess.run(args, check=True, capture_output=True, text=True).stderr
    subprocess.run([BIN, "predict", model, te, "--out", out], check=True)
    ms = int(log.split(" ms;")[0].split()[-1])
    return np.loadtxt(out, dtype=np.float64), ms / 1000


def real(xtr, ytr, xte, objective, rounds, nthread=1, base_score=None, max_bin=256, **kw):
    params = {
        "tree_method": "hist",
        "objective": {"squarederror": "reg:squarederror", "logistic": "binary:logistic"}[objective],
        "nthread": nthread,
        "max_bin": max_bin,
        **kw,
    }
    if base_score is not None:
        params["base_score"] = base_score
    x32, y32 = xtr.astype(np.float32), ytr.astype(np.float32)
    start = time.perf_counter()
    booster = xgb.train(params, xgb.QuantileDMatrix(x32, y32, max_bin=max_bin, nthread=nthread), rounds)
    took = time.perf_counter() - start
    return booster.predict(xgb.DMatrix(xte.astype(np.float32))).astype(np.float64), took


def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


def logloss(y, p):
    p = np.clip(p, 1e-15, 1 - 1e-15)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def check(ok, line):
    global failed
    failed |= not ok
    print(("PASS  " if ok else "FAIL  ") + line, flush=True)


def exact():
    rng = np.random.default_rng(0)
    n = 6000
    x = rng.integers(0, 200, size=(n, 8)).astype(float)
    signal = np.sin(x[:, 0] / 20) * 3 + (x[:, 1] > 90) * x[:, 2] / 50 - x[:, 3] / 80
    y_reg = signal + rng.normal(0, 0.3, n)
    y_cls = (signal + rng.normal(0, 0.5, n) > np.median(signal)).astype(float)
    holes = x.copy()
    holes[rng.random(x.shape) < 0.2] = np.nan
    half = n // 2
    cases = [
        ("reg default", x, y_reg, "squarederror", 0.5, {}),
        ("reg missing values", holes, y_reg, "squarederror", 0.5, {}),
        ("reg mean base score", x, y_reg, "squarederror", None, {}),
        ("reg gamma=5", x, y_reg, "squarederror", 0.5, {"gamma": 5}),
        ("reg lambda=0 mcw=20 depth=9", x, y_reg, "squarederror", 0.5, {"lambda": 0, "min_child_weight": 20, "max_depth": 9}),
        ("cls default", x, y_cls, "logistic", 0.5, {}),
        ("cls missing values", holes, y_cls, "logistic", 0.5, {}),
        ("cls mean base score", x[:, :], (y_cls * (x[:, 5] > 60)), "logistic", None, {}),
        ("cls gamma=1 mcw=5 eta=0.1", holes, y_cls, "logistic", 0.5, {"gamma": 1, "min_child_weight": 5, "learning_rate": 0.1}),
    ]
    for name, data, y, obj, base, kw in cases:
        tag = "exact_" + "".join(c if c.isalnum() else "_" for c in name)
        ours, _ = blood(tag, data[:half], y[:half], data[half:], y[half:], obj, 50, base, **kw)
        theirs, _ = real(data[:half], y[:half], data[half:], obj, 50, base_score=base, **kw)
        gap = np.abs(ours - theirs)
        check(gap.max() < 1e-3, f"exact | {name:30} | max gap {gap.max():.2e} | rows off by >1e-3: {(gap > 1e-3).sum()}/{len(gap)}")

    # Large enough for several feature blocks, row pieces and thinly spread nodes.
    n = 60_000
    x = rng.integers(0, 250, size=(n + 5000, 30)).astype(float)
    y = np.sin(x[:, 0] / 20) * 3 + x[:, 1] * x[:, 20] / 9000 + rng.normal(0, 0.5, len(x))
    x[rng.random(x.shape) < 0.05] = np.nan
    kw = {"max_depth": 10, "min_child_weight": 5}
    ours, _ = blood("exact_large", x[:n], y[:n], x[n:], y[n:], "squarederror", 20, 0.5, **kw)
    theirs, _ = real(x[:n], y[:n], x[n:], "squarederror", 20, nthread=0, base_score=0.5, **kw)
    gap = np.abs(ours - theirs)
    check(gap.max() < 1e-3, f"exact | {'reg 60k x 30 depth=10':30} | max gap {gap.max():.2e} | rows off by >1e-3: {(gap > 1e-3).sum()}/{len(gap)}")


def real_data():
    from sklearn.datasets import load_breast_cancer, load_diabetes
    from sklearn.metrics import roc_auc_score

    for name, load, obj in [("diabetes", load_diabetes, "squarederror"), ("breast cancer", load_breast_cancer, "logistic")]:
        x, y = load(return_X_y=True)
        ours, theirs = [], []
        for seed in range(10):
            order = np.random.default_rng(seed).permutation(len(y))
            cut = len(y) * 3 // 4
            tr, te = order[:cut], order[cut:]
            kw = {"max_depth": 3, "learning_rate": 0.1}
            a, _ = blood(f"real_{name.replace(' ', '_')}_{seed}", x[tr], y[tr], x[te], y[te], obj, 100, **kw)
            b, _ = real(x[tr], y[tr], x[te], obj, 100, **kw)
            loss = rmse if obj == "squarederror" else logloss
            ours.append((loss(y[te], a), 0 if obj == "squarederror" else roc_auc_score(y[te], a)))
            theirs.append((loss(y[te], b), 0 if obj == "squarederror" else roc_auc_score(y[te], b)))
        (la, aa), (lb, ab) = np.mean(ours, 0), np.mean(theirs, 0)
        extra = "" if obj == "squarederror" else f" | AUC {aa:.4f} vs {ab:.4f}"
        check(la <= lb * 1.02, f"real  | {name:14} | 10-split mean loss {la:.4f} vs XGBoost {lb:.4f}{extra}")


def shape(n, k, missing, seed=1):
    rng = np.random.default_rng(seed)
    x = np.round(rng.normal(size=(n + 20_000, k)), 4)
    signal = x[:, 0] * x[:, 1] + np.sin(x[:, 2] * 2) + np.abs(x[:, 3]) - x[:, 4] / 2
    y = (signal + rng.normal(0, 0.5, len(x)) > 0.8).astype(float)
    x[rng.random(x.shape) < missing] = np.nan
    return x[:n], y[:n], x[n:], y[n:]


def speed():
    """Median of 3 alternating runs per thread count. Both times cover binning and training only."""
    import os

    cores = os.cpu_count()
    threads = sorted({1, 4, 8, cores} & set(range(1, cores + 1)))
    print(f"speed | seconds to train       | {'threads':26} " + " ".join(f"{t:>5}" for t in threads))
    for name, n, k, missing, depth, rounds in [
        ("1k x 10", 1_000, 10, 0, 6, 100),
        ("10k x 20", 10_000, 20, 0, 6, 100),
        ("100k x 50", 100_000, 50, 0, 6, 100),
        ("100k x 50, 30% missing", 100_000, 50, 0.3, 6, 100),
        ("5k x 500", 5_000, 500, 0, 6, 100),
        ("1M x 20", 1_000_000, 20, 0, 6, 50),
        ("1M x 20, depth 12", 1_000_000, 20, 0, 12, 20),
    ]:
        if len(sys.argv) > 2 and name not in sys.argv[2:]:
            continue
        xtr, ytr, xte, yte = shape(n, k, missing)
        kw = {"max_depth": depth}
        model, train_csv = WORK / "speed.json", WORK / "speed_train.csv"
        a, _ = blood("speed", xtr, ytr, xte, yte, "logistic", rounds, **kw)
        b, _ = real(xtr, ytr, xte, "logistic", rounds, nthread=0, **kw)
        ours, theirs = {t: [] for t in threads}, {t: [] for t in threads}
        for _ in range(3):
            for t in threads:
                log = subprocess.run(
                    [BIN, "train", train_csv, "--label", "y", "--objective", "logistic", "--out", model]
                    + ["--threads", str(t), "--max-depth", str(depth), "--rounds", str(rounds)],
                    check=True, capture_output=True, text=True,
                ).stderr
                ours[t].append(int(log.split(" ms;")[0].split()[-1]) / 1000)
                theirs[t].append(real(xtr, ytr, xte[:1], "logistic", rounds, nthread=t, **kw)[1])
        us, them = ([float(np.median(d[t])) for t in threads] for d in (ours, theirs))
        for who, row in (("bloodboost", us), ("XGBoost", them)):
            print(f"      | {name:23} {who:26} " + " ".join(f"{v:5.2f}" if v >= 0.1 else f"{v:5.3f}" for v in row))
        la, lb = logloss(yte, a), logloss(yte, b)
        check(la <= lb * 1.05, f"speed | {name:23} best {min(us):.3f}s vs {min(them):.3f}s ({min(them) / min(us):.1f}x) | logloss {la:.4f} vs {lb:.4f}")


def golden():
    """Writes a Blood test holding a small dataset and real XGBoost's predictions for it."""
    rng = np.random.default_rng(7)
    x = rng.integers(0, 12, size=(40, 3)).astype(float)
    y = np.round(x[:, 0] * 0.5 - (x[:, 1] > 5) * 2 + rng.normal(0, 0.2, 40), 2)
    c = (y > np.median(y)).astype(float)
    x[rng.random(x.shape) < 0.15] = np.nan
    rows = [",".join("" if np.isnan(v) else str(int(v)) for v in r) + f",{a!r},{int(b)}" for r, a, b in zip(x, y.tolist(), c)]
    body = "\n".join("    " + r for r in ["a,b,c,y,cls", *rows])
    kw = {"max_depth": 3, "learning_rate": 0.3, "gamma": 0.05}
    text = f"""namespace bloodboost

// Generated by `parity/compare.py golden` with XGBoost {xgb.__version__}. Do not edit.

const GOLDEN_CSV: str = \"\"\"
{body}
    \"\"\"
"""
    for name, target, obj in [("REGRESSION", y, "squarederror"), ("LOGISTIC", c, "logistic")]:
        pred, _ = real(x, target, x, obj, 10, base_score=0.5, **kw)
        cells = ", ".join(repr(round(float(v), 7)) for v in pred)
        text += f"\nconst XGBOOST_{name}: [f32; {len(pred)}] = [{cells}]\n"
    (HERE.parent / "tests" / "golden_tests.blood").write_text(text + GOLDEN_BODY)


GOLDEN_BODY = """
priv fn golden_predictions(objective: Objective, label: str, other: str) -> Vec<f32> needs { std.tasks.Tasks } fails { Error } {
    let x = Table.parse(GOLDEN_CSV)?
    let y = x.take_column(label)?
    x.take_column(other)?
    let tree = TreeParams { max_depth: 3, learning_rate: 0.3, gamma: 0.05 }
    let m = train(x, y, Params { objective, rounds: 10, base_score: .Some(0.5), tree })?
    m.predict(x)
}

priv fn check_close(got: [f32], want: [f32]) {
    assert got.len() == want.len()
    for i in 0..want.len() { assert (got[i] - want[i]).abs() < 0.00001 }
}

test "regression predictions match real XGBoost" {
    provide { std.tasks.PoolTasks } { check_close(golden_predictions(.SquaredError, "y", "cls")?, XGBOOST_REGRESSION) }
}

test "logistic predictions match real XGBoost" {
    provide { std.tasks.PoolTasks } { check_close(golden_predictions(.Logistic, "cls", "y")?, XGBOOST_LOGISTIC) }
}
"""


if __name__ == "__main__":
    WORK.mkdir(exist_ok=True)
    if sys.argv[1:] == ["golden"]:
        golden()
        sys.exit()
    chosen = sys.argv[1:2] if sys.argv[1:2] == ["speed"] else sys.argv[1:] or ["exact", "real", "speed"]
    for name, run in [("exact", exact), ("real", real_data), ("speed", speed)]:
        if name in chosen:
            run()
    sys.exit(failed)
