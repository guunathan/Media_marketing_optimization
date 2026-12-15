import pandas as _yrpd

YREG_ENTRIES = [
    ("y_calibrated_daily_df", "y baseline calibration (plan B)",
     "PySiMMMulator ads revenue (unchanged) + baseline calibrated to public evidence: e-Conomy SEA TH e-commerce growth, "
     "Criteo 11.11 uplift, Priceza 2020 lockdown; ads share of y = YC_TARGET_ADS_SHARE",
     "", "SIM_DERIVED", "pkg:pysimmmulator", 1),
    ("y_true_control_effects_df", "y baseline calibration (plan B)",
     "Ground truth multipliers used to build plan B y (promo / COVID / growth), is_assumed marks values without a public figure",
     "", "SIM_DERIVED", "inline", 1),
    ("y_calibration_targets_df", "y baseline calibration (plan B)",
     "Public calibration targets (e-Conomy SEA, Criteo, Priceza) vs achieved ratio",
     "", "PUBLIC_DERIVED", "inline", 0),
]

for _yr_need in ("data_catalog_df", "_dc_row", "_DC_REG"):
    if _yr_need not in globals():
        raise NameError("รันเซลล์ 'Data catalog & anomaly flags' (กลุ่ม O) ก่อน")
if "y_calibrated_daily_df" not in globals():
    raise NameError("รันเซลล์สร้าง y แผน B (y_baseline_calibration) ก่อน")

_yr_rows = []
for _yr_e in YREG_ENTRIES:
    _yr_name = _yr_e[0]
    _yr_df = globals().get(_yr_name)
    if not isinstance(_yr_df, _yrpd.DataFrame):
        print(f"ข้าม {_yr_name}: ไม่มีตัวแปรนี้ใน notebook")
        continue
    _DC_REG[_yr_name] = _yr_e
    if isinstance(globals().get("_DC_REGISTRY"), list) and not any(r[0] == _yr_name for r in _DC_REGISTRY):
        _DC_REGISTRY.append(_yr_e)
    _yr_rows.append(_dc_row(_yr_name, _yr_df))

_yr_new = _yrpd.DataFrame(_yr_rows)
data_catalog_df = _yrpd.concat([data_catalog_df[~data_catalog_df["table_name"].isin(_yr_new["table_name"])], _yr_new],
                               ignore_index=True)
for _yr_c in ("date_min", "date_max"):
    data_catalog_df[_yr_c] = _yrpd.to_datetime(data_catalog_df[_yr_c], errors="coerce")

print("ลงทะเบียนแล้ว (02 จะโหลดเข้า raw):")
print(data_catalog_df.loc[data_catalog_df["table_name"].isin(_yr_new["table_name"]),
                          ["table_name", "registered", "method", "is_synthetic", "n_rows", "grain", "date_col", "date_min", "date_max"]]
      .to_string(index=False))
_yr_d = y_calibrated_daily_df
print(f"\ny_calibrated_daily_df: {len(_yr_d):,} วัน | ads share ของ y ทั้งช่วง "
      f"{_yr_d['ads_revenue'].sum() / _yr_d['total_revenue_calibrated'].sum():.1%} | "
      "ขั้นต่อไป: รันเซลล์ 02 -> 04 -> 03 -> 04")
