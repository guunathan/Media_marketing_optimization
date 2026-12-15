_need = [n for n in ["result", "cost_metrics_daily_df", "funnel_events_daily_df", "profit_daily_df"] if n not in globals()]
if _need:
    raise NameError(f"ต้องรันเซลล์ที่สร้าง {_need} ก่อน")
CHK_BENCH = {"Facebook": [1.52, 1.88, 2.07, 2.55], "Instagram": [1.52, 1.88, 2.07, 2.55], "TikTok": [1.47],
             "YouTube": [2.04, 2.70], "Google_Search": [3.18, 4.91, 5.21]}
_chs = list(CHK_BENCH)
_rev = CONFIG["basic_params"]["revenue_per_conv"]
_cmc = cost_metrics_daily_df.groupby("channel")[["spend", "conversions"]].sum()
_fun = funnel_events_daily_df.groupby("channel")["funnel_purchases"].sum(min_count=1)
_pf = profit_daily_df.groupby("channel")[["revenue_net", "profit_before_ads", "ad_total_cost", "profit"]].sum()
_r = []
for _ch in _chs:
    _roas = result.channel_roi[_ch] + 1
    _lo, _hi = min(CHK_BENCH[_ch]) * 0.9, max(CHK_BENCH[_ch]) * 1.1
    _fp = _fun.get(_ch, float("nan"))
    _ratio = _cmc.loc[_ch, "conversions"] / _fp if _fp == _fp and _fp > 0 else float("nan")
    _be = _pf.loc[_ch, "ad_total_cost"] / _cmc.loc[_ch, "spend"] / (_pf.loc[_ch, "profit_before_ads"] / (_pf.loc[_ch, "revenue_net"] * 1.07))
    _r.append((_ch, round(_roas, 3), f"{_lo:.2f}-{_hi:.2f}", "ผ่าน" if _lo <= _roas <= _hi else "ไม่ผ่าน",
               round(_ratio, 3), ("ผ่าน" if 0.9 <= _ratio <= 1.1 else "ไม่ผ่าน") if _ratio == _ratio else "ไม่มี funnel",
               round(_pf.loc[_ch, "profit"] / 1e6, 1), round(_be, 2)))
config_check_df = pd.DataFrame(_r, columns=["channel", "roas", "benchmark_range", "check1_roas",
                                            "conv_over_funnel", "check2_funnel", "profit_million_thb", "breakeven_roas"])
print(f"AOV {_rev} บาท | CPM {CONFIG['media_params']['true_cpm']} | CPC {CONFIG['media_params']['true_cpc']}")
print("check 1 ผ่าน:", int((config_check_df["check1_roas"] == "ผ่าน").sum()), "/ 5 | check 2 ผ่าน:",
      int((config_check_df["check2_funnel"] == "ผ่าน").sum()), "/ 2 | ช่องทางกำไรติดลบ:", int((config_check_df["profit_million_thb"] < 0).sum()), "/ 5")
config_check_df
