from lab.rehearsal_transfer.audit import check


def test_public_rehearsal_ledger():
    report = check()
    primary = report["balanced"]["1232"]
    assert primary["test_n"] == 394240 and primary["practice_n"] == 157696
    assert primary["test_vs"]["once"]["wins"] == 60216
    assert primary["test_vs"]["once"]["losses"] == 36547
