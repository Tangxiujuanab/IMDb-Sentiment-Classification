"""Build text-free count matrices. Run before experiment.py to regenerate them."""
from pathlib import Path
import sys, csv, html, tarfile, re, urllib.request, hashlib, shutil
import numpy as np
from scipy.sparse import save_npz
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
URL = "https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"
SEED = 42
def clean(s):
    s = re.sub(r"<[^>]+>", " ", html.unescape(s))
    return " ".join(s.lower().split())

def load(archive):
    rows = {"train": [], "test": []}
    with tarfile.open(archive, mode="r|gz") as tar:
        for member in tar:
            m = re.fullmatch(r"aclImdb/(train|test)/(neg|pos)/(\d+)_(\d+)\.txt",member.name)
            if m is None or not member.isfile():
                continue
            split, group, index, stars = m.groups()
            label = int(group == "pos")
            assert (label == 1 and int(stars) >= 7) or (label == 0 and int(stars) <= 4)
            review = tar.extractfile(member).read().decode("utf-8")
            rows[split].append((label, int(index), clean(review)))
    for seq in rows.values():
        seq.sort(key=lambda t: t[:2])
        assert len(seq) == 25000 and sum(a for a,_,__ in seq)==12500
        assert len(set((a,b) for a,b,_ in seq)) == 25000
    return rows["train"] + rows["test"]

def main():
    archive = Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/"raw"/"aclImdb_v1.tar.gz"
    if not archive.exists():
        if len(sys.argv)>1:
            raise FileNotFoundError(archive)
        archive.parent.mkdir(exist_ok=True)
        partial=archive.with_suffix(".part")
        with urllib.request.urlopen(URL,timeout=120) as src, partial.open("wb") as dst:
            shutil.copyfileobj(src,dst)
        partial.replace(archive)
    with archive.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    print("Archive SHA-256",digest,flush=True)
    expected=DATA/"source.sha256"
    if expected.exists() and expected.read_text().split()[0] != digest:
        raise ValueError("This archive differs from the original Stanford release.")
    rows = load(archive)
    labels = np.array([r[0] for r in rows])
    train, val = train_test_split(np.arange(25000),test_size=5001,
        stratify=labels[:25000],random_state=SEED)
    roles = np.full(50000,"test",dtype="U5")
    roles[train]="fit"
    roles[val]="val"
    DATA.mkdir(exist_ok=True)
    expected.write_text(digest+"  aclImdb_v1.tar.gz\n")
    with (DATA/"labels.csv").open("w",newline="",encoding="utf8") as f:
        w=csv.writer(f);w.writerow(["row","official_split","group_id","label","role"])
        for j,(y,i,_) in enumerate(rows):
            w.writerow([j,"train" if j<25000 else "test",i,y,roles[j]])
    for stage in ["dev","final"]:
        fit_idx=np.flatnonzero(roles=="fit") if stage=="dev" else np.arange(25000)
        other_idx=np.flatnonzero(roles=="val") if stage=="dev" else np.arange(25000,50000)
        for order in (1,2):
            # Each vocabulary uses only the fitting portion of this stage.
            cv=CountVectorizer(lowercase=False,ngram_range=(1,order),
                min_df=2,max_features=50000,dtype=np.int32)
            X=cv.fit_transform(rows[i][2] for i in fit_idx)
            Z=cv.transform(rows[i][2] for i in other_idx)
            for subset, mat in [("fit",X),("eval",Z)]:
                mat.sort_indices()
                save_npz(DATA/f"{stage}_{order}_{subset}.npz",mat)
            print(stage,order,X.shape,Z.shape,flush=True)
            del X,Z,cv
if __name__=="__main__":
    main()
