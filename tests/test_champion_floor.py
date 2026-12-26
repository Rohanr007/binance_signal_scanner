from model_registry import compute_live_shadow_scoreboard


def test_exact_model_cannot_count_subfloor_predictions():
    def row(i, pred, gate, status="WIN2", fp="weights"):
        return dict(sym="BTCUSDT", tf="1h", dir="LONG", bar_ts=str(i), r=1., status=status,
                    model_preds={"lgbm":pred}, model_gates={"lgbm":gate}, model_fingerprints={"lgbm":fp})
    rows = [row(0,.009,True), row(1,.01,True), row(2,.4,False), row(3,.001,True,"UNFILLED"),
            row(4,.1,True,"UNFILLED"), row(5,.2,True,fp="older")]
    check = compute_live_shadow_scoreboard({"__shadow_ledger__":rows},exact_model=("lgbm","weights"))
    assert check["lgbm"]["taken_n"] == 1
    assert check["lgbm"]["unfilled_n"] == 1
    assert check["live"]["taken_n"] == 0
