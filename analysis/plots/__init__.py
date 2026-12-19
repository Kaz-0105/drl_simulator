"""図の種類。1 種類 1 ファイルで，ファイル名の先頭は分類の記号（docs/todo/analysis-plan.md の「図の分類」）。

読み込む順が登録の順になり，`figures: all` の図もこの順に並ぶ。
"""
from analysis.plots import (  # noqa: F401
    a_bar,
    a_box,
    a_num_best,
    a_improvement,
    a_scatter,
    b_sweep,
    c_time_series,
    c_trajectory,
    d_heatmap,
    e_phase_share,
    e_phase_outflow,
    e_phase_timeline,
    e_phase_distribution,
    f_reward,
    g_calc_time,
)
