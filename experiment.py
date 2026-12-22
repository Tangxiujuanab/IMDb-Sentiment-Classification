"""Reproduce all scores from the provided sparse feature dataset."""
from pathlib import Path
import csv, json, sys, warnings
import numpy as np
from scipy.sparse import load_npz
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.exceptions import ConvergenceWarning
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parent
DATA=ROOT/"data"
OUT=ROOT/"results"
SEED=42
def svm(c, raw_counts=False):
    # Optimize the primal for unscaled counts, which are poorly conditioned
    # for dual coordinate descent. Both use the same L2 squared-hinge objective.
    return LinearSVC(C=c,dual=not raw_counts,loss="squared_hinge",penalty="l2",
                     random_state=SEED,max_iter=20000,tol=1e-5 if raw_counts else 1e-4)

def score(model, X,y,Z,t,name,order,rep,c=None):
    if model is None:
        pred=np.zeros_like(t)
    else:
        model.fit(X,y)
        pred=model.predict(Z)
    tn,fp,fn,tp=confusion_matrix(t,pred,labels=[0,1]).ravel().tolist()
    row=dict(model=name,ngrams="1" if order==1 else "1+2",features=rep,C=c,
        accuracy=accuracy_score(t,pred),macro_f1=f1_score(t,pred,average="macro"),
        TN=tn,FP=fp,FN=fn,TP=tp)
    print(name,order,rep,c,round(row["accuracy"],5),round(row["macro_f1"],5),flush=True)
    return row

def write(name,records):
    with (OUT/name).open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=records[0].keys())
        w.writeheader();w.writerows(records)

def main():
    warnings.simplefilter("error", ConvergenceWarning)
    OUT.mkdir(exist_ok=True)
    with (DATA/"labels.csv").open(encoding="utf8") as f: rows=list(csv.DictReader(f))
    labels=np.array([int(r["label"]) for r in rows])
    role=np.array([r["role"] for r in rows])
    assert np.array_equal(np.bincount(labels[:25000]),[12500,12500])
    assert np.array_equal(np.bincount(labels[25000:]),[12500,12500])
    def get(stage,order):
        x,z=(load_npz(DATA/f"{stage}_{order}_{side}.npz") for side in ["fit","eval"])
        y,t=(labels[role=="fit"],labels[role=="val"]) if stage=="dev" else (labels[:25000],labels[25000:])
        assert 0 < x.shape[1] <= 50000 and x.shape[1] == z.shape[1]
        assert x.shape[0] == len(y) and z.shape[0] == len(t)
        tf=TfidfTransformer(norm="l2",use_idf=True,smooth_idf=True)
        return x,y,z,t,tf.fit_transform(x),tf.transform(z)
    dev=[]
    for order in (1,2):
        x,y,z,t,X,Z=get("dev",order)
        dev.append(score(svm(1,raw_counts=True),x,y,z,t,"LinearSVC",order,"counts",1))
        for c in ((1,) if order==1 else (0.1,1,10)):
            dev.append(score(svm(c),X,y,Z,t,"LinearSVC",order,"tfidf",c))
        if order==2:
            dev.append(score(LogisticRegression(C=1,max_iter=1000,tol=1e-6),X,y,Z,t,
                             "LogisticRegression",order,"tfidf",1))
    candidates=[a for a in dev if a['model']=="LinearSVC" and a["ngrams"]=="1+2" and a["features"]=="tfidf"]
    best=max(candidates,key=lambda a:(a["macro_f1"],-a["C"]))
    write("validation.csv",dev)
    # The prespecified target is a linear SVM. Never select its C on test scores.
    c=best["C"]
    (OUT/"selection.json").write_text(json.dumps(best,indent=2)+"\n")
    print("Validation-selected C:",c,flush=True)
    test=[]
    for order in (1,2):
        x,y,z,t,X,Z=get("final",order)
        if order==1:
            test.append(score(None,X,y,Z,t,"ConstantNegative",1,"tfidf"))
            test.append(score(MultinomialNB(),X,y,Z,t,"MultinomialNB",1,"tfidf"))
        test.append(score(LogisticRegression(C=1,max_iter=1000,tol=1e-6),X,y,Z,t,
                          "LogisticRegression",order,"tfidf",1))
        chosen=1 if order==1 else c
        test.append(score(svm(chosen),X,y,Z,t,"LinearSVC",order,"tfidf",chosen))
    write("test.csv",test)

if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
