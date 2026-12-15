_lx_old = experiment_results_df.copy() if "experiment_results_df" in globals() else None
lx_build_experiments("calibrated")
LX_RELOAD_TABLES = {"experiment_design_df", "experiment_assignment_df", "experiment_unit_daily_df", "experiment_results_df"}

def _lx_quality(r):
    r = r.assign(abs_err=(r["incremental_roas"] - r["true_incremental_roas"]).abs(),
                 ci_width=r["iroas_ci_high"] - r["iroas_ci_low"])
    return r.groupby(["test_type", "channel"]).agg(n=("abs_err", "size"), iroas_measured=("incremental_roas", "mean"),
                                                   iroas_true=("true_incremental_roas", "mean"), abs_err=("abs_err", "mean"),
                                                   ci_width=("ci_width", "mean"), ci_covers_truth=("ci_covers_truth", "mean"))

if not LX_REVENUE_BASE_USED.startswith("y_calibrated"):
    print("ยังไม่ได้ใช้ y แผน B (ดูคำเตือนด้านบน) -> รันเซลล์ y แผน B ก่อนแล้วรันเซลล์นี้ใหม่")
else:
    _q_new = _lx_quality(experiment_results_df)
    if _lx_old is not None:
        _q_old = _lx_quality(_lx_old)
        _cmp = _q_new[["n", "iroas_true"]].join(_q_old[["iroas_measured", "abs_err", "ci_width"]].add_suffix("_sim_base"))
        _cmp = _cmp.join(_q_new[["iroas_measured", "abs_err", "ci_width", "ci_covers_truth"]].add_suffix("_plan_b"))
        print("คุณภาพ lift test: ฐาน sim เดิม vs ฐาน y แผน B (abs_err = |วัดได้ - จริง| เฉลี่ย, ci_width = ความกว้าง CI 95% ของ iROAS)")
        display(_cmp.round(3))
        print(f"abs_err เฉลี่ยทั้งหมด: {(_lx_old['incremental_roas'] - _lx_old['true_incremental_roas']).abs().mean():.3f} -> "
              f"{(experiment_results_df['incremental_roas'] - experiment_results_df['true_incremental_roas']).abs().mean():.3f} | "
              f"CI ครอบค่าจริง {experiment_results_df['ci_covers_truth'].mean():.0%}")
    else:
        display(_q_new.round(3))
