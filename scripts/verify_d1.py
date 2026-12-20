"""Recompute the five D1 change scores from the shared maps and evidence."""
import csv
import json
from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1] / "data" / "baselines" / "D1"
SHAPE = (610, 460, 165)
LOW = np.array([-.10, -4.60, -.10])
if not __debug__:
    raise SystemExit("Run without -O. All checks must be enabled.")


def read(name):
    return json.loads((ROOT / name).read_bytes())


def rows(name):
    with (ROOT / name).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def grid(code):
    xyz = np.column_stack(np.unravel_index(np.cumsum(code), SHAPE))
    return (LOW + (xyz + .5) * .02).astype("f")


def near(x, y, radius):
    return cKDTree(y).query(x, distance_upper_bound=radius)[0] < radius


def free(x, bits):
    v = np.floor((x - LOW) / .02).astype(np.int32)
    assert np.all((v >= 0) & (v < SHAPE))
    i = (v[:, 0] * SHAPE[1] + v[:, 1]) * SHAPE[2] + v[:, 2]
    return ((bits[i // 8] >> (7 - i % 8)) & 1) > 0


def assign(pred, truth, tau):
    if not len(pred) or not len(truth):
        return np.full(len(pred), -1, dtype=int)
    graph = cKDTree(pred).sparse_distance_matrix(
        cKDTree(truth), tau, output_type="coo_matrix").tocsr()
    graph.sort_indices()
    return maximum_bipartite_matching(graph, perm_type="column")


def check(row, maps, ev):
    name = row["method"]
    tau = read("calibration.json")["tolerance_m"]
    cfg = read("index.json")
    events = read("events.json")
    used = {e["name"]: np.zeros(e["observed"], dtype=bool) for e in events}
    by_phase = [x for x in rows("rounds_scored.csv") if x["method"] == name]
    assert [int(x["phase"]) for x in by_phase] == list(range(2, 11))
    totals = {k: np.zeros(3, dtype=np.int64) for k in ("add", "del")}
    old = grid(maps[name + "_p01"])
    for ph, saved in enumerate(by_phase, 2):
        end = cfg["cut"][ph - 1] - 1
        new = grid(maps[f"{name}_p{ph:02d}"])
        assert (len(old), len(new)) == (int(saved["from_cells"]), int(saved["to_cells"]))
        same = np.vstack([ev["truth__" + k] for k in cfg["flags"][str(ph)]
                          if k in cfg["flags"][str(ph - 1)]])
        for sign, a, b in (("add", new, old), ("del", old, new)):
            pred = a[~near(a, b, tau)]
            active = [e["name"] for e in events
                      if e["sign"] == sign and e["phase"] <= ph <= e["through"]]
            known = near(pred, ev[f"hits{ph:02d}"], .04)
            known &= near(pred, ev[f"hits{ph - 1:02d}"], .04)
            tp = np.zeros(len(pred), bool)
            if active:
                parts, refs, ids = [], [], []
                for key in active:
                    valid = ev[key + "__frame"] <= end
                    pts = ev[key + "__x"]
                    ix = np.flatnonzero(valid & ~used[key])
                    parts.append(pts[ix])
                    refs.append(pts[valid])
                    ids.append(ix)
                hit = assign(pred, np.vstack(parts), tau)
                tp = hit >= 0
                assert tp.sum() == len(np.unique(hit[tp]))
                start = 0
                for key, ix in zip(active, ids):
                    take = hit[(hit >= start) & (hit < start + len(ix))] - start
                    used[key][ix[take]] = True
                    start += len(ix)
                known |= near(pred, np.vstack(refs), tau + 1e-8)
            if sign == "add":
                known |= free(pred, ev[f"free{ph:02d}"]) | near(pred, ev[f"temp{ph:02d}"], .05)
            else:
                known |= near(pred, same, .04)
            fp = known & ~tp
            counts = np.array([tp.sum(), fp.sum(), (~(tp | fp)).sum()])
            assert counts.sum() == len(pred)
            expected = [int(saved[sign + "_" + s]) for s in ("tp", "fp", "unknown")]
            assert counts.tolist() == expected, (name, ph, sign, counts, expected)
            totals[sign] += counts
        old = new
    records = [e for e in rows("events_scored.csv") if e["method"] == name]
    assert len(records) == len(events)
    for e in records:
        assert used[e["name"]].sum() == int(e["matched"])
    macro = 0.
    for sign, (tp, fp, uk) in totals.items():
        n = sum(e["observed"] for e in events if e["sign"] == sign)
        fn = n - tp
        assert [tp, fp, fn, uk] == [int(row[sign + "_" + t]) for t in ("tp","fp","fn","uncertain")]
        for suffix, metric in (("recall", tp/n), ("precision", tp/(tp+fp)),
                               ("f1", 2*tp/(2*tp+fp+fn))):
            assert abs(metric - float(row[sign+"_"+suffix])) < 1e-9
        macro += tp/(2*tp + fp + fn)
    tp, fp, uk = totals["add"] + totals["del"]
    assert [tp, fp, uk, tp + fp] == [int(row[t]) for t in ("tp","fp","uncertain","judged")]
    assert int(row["fn"]) + tp == 15464
    assert abs(fp/(tp+fp) - float(row["error_ratio"])) < 1e-9
    assert abs(uk/(tp+fp+uk) - float(row["unknown_share"])) < 1e-9
    assert abs(macro - float(row["macro_F1"])) < 1e-9
    print(f"{name:2} TP={tp} FP={fp} unknown={uk} macro_F1={macro:.8f} PASS", flush=True)


if __name__ == "__main__":
    subjects = rows("summary.csv")
    assert len(subjects) == 5 and {e["method"] for e in subjects} == {"L","V","B","X1","X2"}
    train, hold = rows("mapping_input.csv"), rows("holdout.csv")
    assert (len(train), len(hold)) == (1183,120)
    for key in ("depth_ns", "cloud_ns"):
        assert not {e[key] for e in train} & {e[key] for e in hold}
    with np.load(ROOT / "maps.npz", allow_pickle=False) as maps:
        with np.load(ROOT / "evidence.npz", allow_pickle=False) as evidence:
            ev = {k: evidence[k] for k in evidence.files}
        for record in subjects:
            check(record, maps, ev)
    print("PASS | 50 maps, 45 transitions, 50 event matches")

