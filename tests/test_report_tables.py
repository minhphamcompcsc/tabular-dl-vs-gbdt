"""Report tables: Vietnamese number format, display names, and a page-width layout."""
import pandas as pd

from src import plots


def _rows():
    rows = []
    for model, hw, base in (("xgboost", "CPU: Intel", 0.92), ("mlp", "GPU: NVIDIA", 0.91)):
        for seed in range(3):
            for metric, value in (("roc_auc", base + seed / 1000), ("accuracy", base - 0.05)):
                rows.append(dict(dataset="adult", model=model, seed=seed, n_trials=40, n_train=100,
                                 metric_name=metric, metric_value=value, train_time_s=12.5 + seed,
                                 n_params=22273, hardware=hw, git_commit="abc"))
    return pd.DataFrame(rows)


def test_number_format_is_vietnamese():
    assert plots._num(0.91234, 4) == "0,9123"
    assert plots._num(48842, 0) == "48.842"
    assert plots._fmt(9.321, 1.051, 2) == "9,32 ± 1,05"


def test_main_table_uses_display_names_and_primary_metric():
    t = plots.table_main(_rows(), metrics=["roc_auc", "rmse"])
    assert list(t.columns) == ["Mô hình", "Adult ROC-AUC"]
    assert list(t["Mô hình"]) == ["XGBoost", "MLP"]
    assert t.iloc[0, 1].startswith("**0,92")  # best mean is bold


def test_cost_table_is_one_row_per_model_with_grouped_header():
    df = _rows()
    t = plots.table_cost(df)
    assert list(t.columns) == ["Mô hình", "Thời gian (giây): Adult", "Số tham số: Adult"]
    assert t.loc[t["Mô hình"] == "MLP", "Số tham số: Adult"].item() == "22.273"
    tex = plots.to_latex(t, "cap", "tab:x", plots.cost_header_groups(t))
    assert "\\begin{table}[H]" in tex and "\\cmidrule(lr){2-2}" in tex
    assert "Mô hình & Adult & Adult" in tex  # group prefix stripped from column names
    assert tex.index("\\end{tabular}") < tex.index("\\caption")  # caption below, like the report
    assert plots.hardware_note(df) == "XGBoost trên CPU; MLP trên GPU"


def test_negative_numbers_get_a_minus_sign_in_latex():
    tex = plots.to_latex(pd.DataFrame({"a": ["x"], "b": ["-0,0164"]}), "c", "tab:y")
    assert "$-$0,0164" in tex
