import sqlite3

from wintrader import pressure, pulse


def test_matching():
    con = sqlite3.connect(":memory:")
    con.executescript("""
    CREATE TABLE depth(pair,seen,imbalance);
    CREATE TABLE shadow(pair,horizon,origin,issued,imbalance);
    CREATE TABLE minute_flow(pair,origin,issued,imbalance);
    CREATE TABLE calls(pair,horizon,origin,issued,p,price,outcome,version,target,resolved);
    INSERT INTO depth VALUES('X',89,-1),('X',119,1),('X',120,-1);
    INSERT INTO shadow VALUES('X','1m',120,124,-1);
    INSERT INTO minute_flow VALUES('X',120,123,1);
    """)
    con.execute("INSERT INTO calls VALUES('X','1m',120,124,.2,10,12,?,180,182)", (pulse.VERSION,))
    assert not pressure.observations(con, "X", 181)
    rows = pressure.observations(con, "X", 182)
    assert len(rows) == 1 and rows[0]["seen"] == 119 and rows[0]["issued"] == 123
    same = pressure.report(rows)[1]
    assert same["book"] == same["flow"] == 1 and same["reference"] == 0
    con.execute("DELETE FROM depth WHERE seen=119")
    assert not pressure.observations(con, "X", 182)


def test_levels():
    assert pressure.largest([["5", "3"], ["4", "1"]]) == (5, 0.75)
    con = sqlite3.connect(":memory:")
    con.executescript("""
    CREATE TABLE walls(pair,seen,bid,bs,ask,asize);
    INSERT INTO walls VALUES('X',20,4,.5,6,.3),('X',50,4,.6,5,.7);
    """)
    report = pressure.levels(con, "X", 52)
    assert report["bcount"] == 2 and report["acount"] == 1
    assert pressure.levels(con, "X", 96) is None
