"""Offline DAG comparison. Run from the repository root with Python 3.11+."""
import csv
import json
from fractions import Fraction as F
from graphlib import TopologicalSorter
from math import prod
from pathlib import Path
from statistics import mean

from src.data.models import QBAFGraph, QBAFNode
from src.qbaf.solver import get_solver


def evaluate(row):
    nodes = {k: QBAFNode(id=k, text="", tau=t, sigma=t, is_claim=k == "phi")
             for k, t in row["tau"].items()}
    g = QBAFGraph(nodes=nodes, edges=row["edges"])
    parents = {x: (g.supporters_of(x), g.attackers_of(x)) for x in nodes}
    order = TopologicalSorter({x: s+a for x,(s,a) in parents.items()})
    i, d, q, bound = {}, {}, {}, {}
    for x in order.static_order():
        s, a = parents[x]
        t = F(str(row["tau"][x]))
        def mass(group, scores):
            return 1-prod(1-scores[y] for y in group)
        i[x] = t+(1-t)*mass(s,i)-t*mass(a,i)
        support, attack = mass(s,d), mass(a,d)
        net = support-attack
        d[x] = t+((1-t) if net >= 0 else t)*net
        bound[x] = (abs(1-2*t)*min(support,attack)
                    +(1-t)*sum(bound[y] for y in s)+t*sum(bound[y] for y in a))
        z = sum((q[y] for y in s),F(0))-sum(q[y] for y in a)
        q[x] = t+((1-t) if z >= 0 else -t)*z*z/(1+z*z)
        if abs(i[x]-d[x]) > bound[x]:
            raise ArithmeticError(x)
    return g, dict(ISBP=i["phi"], DF=d["phi"], QE=q["phi"]), bound["phi"]


def decision(v):
    label = "Yes" if v >= F(1,2) else "No"
    return label, "UNCERTAIN" if F(45,100) <= v <= F(55,100) else label


def replay(row):
    graph, values, bound = evaluate(row)
    result = get_solver().solve(graph, row["case"])
    if not result.converged or max(abs(result.sigma_phi-row["ref"]),
            abs(result.sigma_phi-float(values["ISBP"]))) > 1e-12:
        raise ValueError(row["case"])
    if decision(values["ISBP"]) != (row["label"],row["policy"].upper()
            if row["policy"].lower()=="uncertain" else row["policy"]):
        raise ValueError((row["case"],row["policy"],values))
    for name,v in values.items():
        label,policy = decision(v)
        yield dict(task=row["task"],case=row["case"],gold=row["gold"],method=name,
                   score=float(v),label=label,policy=policy,correct=int(label==row["gold"]),
                   delta=float(abs(v-values["ISBP"])),flip=int(label!=row["label"]),
                   policy_change=int(policy!=decision(values["ISBP"])[1]),
                   df_bound=float(bound),certified=int(abs(values["ISBP"]-F(1,2))>bound))


def summarize(rows):
    def f1(y):
        return 2*sum(r["label"]==r["gold"]==y for r in rows)/sum(
            (r["label"]==y)+(r["gold"]==y) for r in rows)
    covered = [r for r in rows if r["policy"]!="UNCERTAIN"]
    return dict(n=len(rows),correct=sum(r["correct"] for r in rows),
                macro_f1=mean(map(f1,["Yes","No"])),covered=len(covered),
                covered_correct=sum(r["correct"] for r in covered),
                shifted=sum(r["delta"]>0 for r in rows),mad=mean(r["delta"] for r in rows),
                flips=sum(r["flip"] for r in rows),gains=sum(r["flip"]*r["correct"] for r in rows),
                policy_changes=sum(r["policy_change"] for r in rows),
                positive_df_bound=sum(r["df_bound"]>0 for r in rows),
                certified=sum(r["certified"] for r in rows))


if __name__ == "__main__":
    data = json.loads(Path("graphs.json").read_text())
    rows = [r for case in data for r in replay(case)]
    summary = []
    for task,n in [("hearsay",94),("contract_nli",82)]:
        for name in ("ISBP","DF","QE"):
            subset = [r for r in rows if r["task"]==task and r["method"]==name]
            if len(subset)!=n or len({r["case"] for r in subset})!=n:
                raise ValueError(task)
            summary.append(dict(task=task,method=name,**summarize(subset)))
    for path,records in [("scores.csv",rows),("summary.csv",summary)]:
        with open(path,"w",newline="") as out:
            writer = csv.DictWriter(out,fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
