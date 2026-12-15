from __future__ import annotations

import pandas as pd


def build(ns: dict) -> dict:
    conversion_value_daily_df = ns.get("conversion_value_daily_df")
    orders_benchmark_df = pd.DataFrame(
        [
            (
                "Salesfire Trends",
                "items_per_order",
                3.81,
                "ย้อนหลัง 12 เดือน (ม.ค.-ธ.ค. 2026)",
                "ร้านค้าออนไลน์ที่ใช้ Salesfire (สหราชอาณาจักร), ไม่ระบุจำนวนร้าน",
                "https://trends.salesfire.co.uk/insights/average-order-items",
            ),
            (
                "Top Growth Marketing",
                "returning_revenue_share_pct",
                38.5,
                "12 เดือน 2025-2026",
                "ค่ากลาง 33 ร้าน DTC, 24.7M sessions, 325,177 transactions, GA4 newVsReturning (IQR 31.3-45.7)",
                "https://topgrowthmarketing.com/dtc-ecommerce-benchmarks/returning-vs-new-customers/",
            ),
            (
                "Metorik",
                "aov_new_usd_store_median",
                99.0,
                "2025",
                "65M+ orders, 6,000+ ร้าน WooCommerce, ค่ากลางรายร้าน",
                "https://metorik.com/blog/returning-vs-new-customer-value-benchmarks",
            ),
            (
                "Metorik",
                "aov_returning_usd_store_median",
                108.0,
                "2025",
                "65M+ orders, 6,000+ ร้าน WooCommerce, ค่ากลางรายร้าน (ถ่วงน้ำหนักแล้วกลับด้าน: new 117 / returning 94)",
                "https://metorik.com/blog/returning-vs-new-customer-value-benchmarks",
            ),
            (
                "KPMG",
                "thai_vat_rate_pct",
                7.0,
                "ใช้ตลอด 2015-2025, ต่ออายุถึง 2027-09-30",
                "อัตราลดจาก 10%",
                "https://kpmg.com/us/en/taxnewsflash/news/2026/09/thailand-reduced-7-percent-vat-rate-extended-through-september-2027.html",
            ),
        ],
        columns=["source", "metric", "value", "period", "note", "source_url"],
    )
    _rob = orders_benchmark_df.set_index("metric")["value"]
    RO_VAT_RATE = _rob["thai_vat_rate_pct"] / 100
    RO_UNITS_PER_ORDER = float(_rob["items_per_order"])
    RO_RET_REV_SHARE = _rob["returning_revenue_share_pct"] / 100
    RO_AOV_RATIO = _rob["aov_returning_usd_store_median"] / _rob["aov_new_usd_store_median"]
    RO_RET_ORDER_SHARE = float(
        RO_RET_REV_SHARE / RO_AOV_RATIO / (RO_RET_REV_SHARE / RO_AOV_RATIO + (1 - RO_RET_REV_SHARE))
    )
    if "conversion_value_daily_df" not in ns:
        raise NameError("run the conversion_value step first")
    _ro = (
        conversion_value_daily_df[["date", "channel", "conversions", "conversion_value"]]
        .rename(columns={"conversions": "orders", "conversion_value": "revenue"})
        .copy()
    )
    _ro["aov"] = (_ro["revenue"] / _ro["orders"].where(_ro["orders"] > 0)).round(4)
    _ro["revenue_net"] = (_ro["revenue"] / (1 + RO_VAT_RATE)).round(2)
    _ro["vat_on_sales"] = (_ro["revenue"] - _ro["revenue_net"]).round(2)
    _ro["units_per_order"] = RO_UNITS_PER_ORDER
    _ro["units_sold"] = (_ro["orders"] * RO_UNITS_PER_ORDER).round(4)
    _ro["returning_customer_orders"] = (_ro["orders"] * RO_RET_ORDER_SHARE).round(4)
    _ro["new_customer_orders"] = (_ro["orders"] - _ro["returning_customer_orders"]).round(4)
    _den = 1 - RO_RET_ORDER_SHARE + RO_RET_ORDER_SHARE * RO_AOV_RATIO
    _ro["aov_new"] = (_ro["aov"] / _den).round(4)
    _ro["aov_returning"] = (_ro["aov"] * RO_AOV_RATIO / _den).round(4)
    _ro["revenue_returning"] = (_ro["revenue"] * RO_RET_REV_SHARE).round(2)
    _ro["revenue_new"] = (_ro["revenue"] - _ro["revenue_returning"]).round(2)
    _ro["source_note"] = (
        "orders=sim conversions; units=Salesfire 3.81; returning=TopGrowth 38.5% rev + Metorik AOV 108/99; VAT 7% incl."
    )
    _ro["is_imputed"] = 1
    orders_revenue_daily_df = _ro.sort_values(["date", "channel"]).reset_index(drop=True)
    return {
        "orders_benchmark_df": orders_benchmark_df,
        "RO_VAT_RATE": RO_VAT_RATE,
        "RO_UNITS_PER_ORDER": RO_UNITS_PER_ORDER,
        "RO_RET_REV_SHARE": RO_RET_REV_SHARE,
        "RO_AOV_RATIO": RO_AOV_RATIO,
        "RO_RET_ORDER_SHARE": RO_RET_ORDER_SHARE,
        "orders_revenue_daily_df": orders_revenue_daily_df,
    }
