"""Verify projection bookkeeping and the two held-out assignment receipts."""
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
def main():
    data=json.loads((HERE/"results.json").read_text())
    total=0
    for fold in data["folds"]:
        assert fold["test"]==1-fold["fit"]
        result=fold["methods"]
        assert set(result)=={"full","ta","normalized","st_recorded",*(f"st_{i}" for i in range(8))}
        t=result["full"]["tail_probe"]
        total+=t["positions"]
        assert 0<t["teacher_tail"]<1 and 0<t["base_tail"]<1
        for k in ("ta","normalized"):
            for key in ("positions","teacher_tail","base_tail"):
                assert result[k]["tail_probe"][key]==t[key]
        for r in result.values():
            for ref in ("full","historical_A"):
                x=r[ref]
                energy=np.asarray([0.,*(x["projected2"][str(k)] for k in (1,4,8)),x["error2"]])
                assert np.isfinite(energy).all() and (np.diff(energy)>=-1e-6).all()
                assert np.isclose(x["A_axis2"],x["signed_A_axis_difference"]**2)
                assert x["A_axis2"]<=x["error2"]+1e-6
        assert result["full"]["full"]["error2"]==0
    assert total==129979 and {x["fit"] for x in data["folds"]}=={0,1}
    print("Validated both independent prompt folds, all 24 gradient receipts and both references.")
if __name__=="__main__":
    main()
