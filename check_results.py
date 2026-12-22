"""Validate row alignment, score calculations and validation-only C selection."""
from pathlib import Path
import csv,json
from math import isclose
from scipy.sparse import load_npz
import numpy as np
base=Path(__file__).resolve().parent
def read(name):
    with (base/name).open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))
rows=read("data/labels.csv")
assert len(rows)==50000
assert [int(r["row"]) for r in rows]==list(range(50000))
assert len({(r["official_split"],r["label"],r["group_id"]) for r in rows})==50000
assert all((r["role"]=="test")== (r["official_split"]=="test")== (int(r["row"])>=25000) for r in rows)
for stage,count1,count2 in [("dev",19999,5001),("final",25000,25000)]:
    for order in [1,2]:
        for side,n in [("fit",count1),("eval",count2)]:
            m=load_npz(base/f"data/{stage}_{order}_{side}.npz")
            assert m.shape[0]==n and 0<m.shape[1]<=50000 and m.nnz>0 and m.data.min()>0
for split,n,role,expected in [("validation",5001,"val",7),("test",25000,"test",6)]:
    scores=read("results/"+split+".csv")
    assert len(scores)==expected
    pos=sum(int(r["label"]) for r in rows if r["role"]==role)
    for r in scores:
        tn,fp,fn,tp=(int(r[key]) for key in ["TN","FP","FN","TP"])
        assert tp+fn==pos and tn+fp==n-pos
        assert isclose((tn+tp)/n,float(r["accuracy"]))
        assert isclose(tp/(2*tp+fp+fn)+tn/(2*tn+fp+fn),float(r["macro_f1"]))
    if split=="validation":
        grid=[r for r in scores if r["model"]=="LinearSVC" and r["ngrams"]=="1+2" and r["features"]=="tfidf"]
        assert sorted(float(r["C"]) for r in grid)==[0.1,1,10]
        chosen=max(grid,key=lambda r:(float(r["macro_f1"]),-float(r["C"])))
        assert json.loads((base/"results/selection.json").read_text())["C"]==float(chosen["C"])
    else:
        final=next(r for r in scores if r["model"]=="LinearSVC" and r["ngrams"]=="1+2")
        assert float(final["C"])==float(chosen["C"])
print("Verified 50,000 labels, 8 matrices, 13 scores and validation-only C selection.")
