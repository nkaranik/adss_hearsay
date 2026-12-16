import json
from pathlib import Path
from graphlib import CycleError
import pytest
from compare import F, decision, evaluate, replay, summarize

def fixture(t):
    return dict(tau=dict(phi=t, a=.8, b=.8),edges=[
        dict(source="a",target="phi",type="support"),
        dict(source="b",target="phi",type="attack")])

def test_conflict():
    _,v,b = evaluate(fixture(.2))
    assert v == {"ISBP":F(68,100),"DF":F(1,5),"QE":F(1,5)}
    assert b == F(48,100)
    assert evaluate(fixture(.8))[1]["ISBP"] == F(32,100)

def test_single_support():
    row = fixture(.5)
    row["edges"].pop()
    assert evaluate(row)[1] == {"ISBP":F(9,10),"DF":F(9,10),"QE":F(57,82)}

def test_boundary():
    for x in [45,50,55]:
        assert decision(F(x,100)) == ("Yes" if x>=50 else "No","UNCERTAIN")

def test_reject_cycle():
    row = fixture(.5)
    row["edges"].append(dict(source="phi",target="a",type="support"))
    with pytest.raises(CycleError):
        evaluate(row)

def test_archive():
    cases=json.loads(Path("graphs.json").read_text())
    assert len({c["case"] for c in cases})==len(cases)==176
    rows=[r for c in cases for r in replay(c)]
    for task,counts,held,cert in [
        ("hearsay",[80,78,79],[78,76,76],85),
        ("contract_nli",[77,78,78],[73,74,74],81)]:
        pilots = [23,49,59] if task=="hearsay" else [12,13,20,39]
        for j,name in enumerate(["ISBP","DF","QE"]):
            sub=[r for r in rows if r["task"]==task and r["method"]==name]
            assert summarize(sub)["correct"] == counts[j]
            retained=[r for r in sub if int(r["case"][-4:]) not in pilots]
            assert summarize(retained)["correct"] == held[j]
            assert summarize(sub)["certified"] == cert
            if name=="DF":
                assert all(not r["flip"] for r in sub if r["certified"])
