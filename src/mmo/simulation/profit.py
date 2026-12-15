from __future__ import annotations

import pandas as pd


def build(ns: dict) -> dict:
    orders_revenue_daily_df = ns.get("orders_revenue_daily_df")
    vat_fees_daily_df = ns["vat_fees_daily_df"]
    profit_benchmark_df = pd.DataFrame(
        [
            (
                "NRF + Happy Returns",
                "online_return_rate_pct",
                19.3,
                "2025 (เผยแพร่ 2025-10-15)",
                "ผู้บริโภค 2,006 คน + ผู้บริหาร ecommerce 358 คน, สหรัฐฯ; อัตรารวมทุกช่องทาง 15.8%",
                "https://nrf.com/media-center/press-releases/consumers-expected-to-return-nearly-850-billion-in-merchandise-in-2025",
            ),
            (
                "Damodaran (NYU Stern)",
                "gross_margin_pct",
                33.18,
                "ม.ค. 2026",
                "Retail (General) 23 บริษัท สหรัฐฯ; ช่วงของกลุ่ม retail อื่น 21.96 (Automotive) - 35.30 (Special Lines)",
                "https://pages.stern.nyu.edu/~adamodar/New_Home_Page/datafile/margin.html",
            ),
            (
                "Shippo",
                "shipping_pct_of_order_value",
                10.0,
                "ช่วง holiday 2017 (บทความ 2018-10-15)",
                "ค่าที่เลือกอยู่ระหว่างขอบ top 1/5 (< 7%) และ bottom 1/5 (>= 14%) ของลูกค้า Shippo",
                "https://goshippo.com/blog/e-tailers-spend-7-percent-of-sales-on-shipping",
            ),
            (
                "Beauchamp Sullivan & Co. via Shopify",
                "repeat_purchase_rate_pct",
                18.8,
                "ไม่ระบุปี",
                "ลูกค้า DTC 156,000+ คน; consumables 22-44%, fashion 10-17%",
                "https://www.shopify.com/enterprise/blog/ecommerce-customer-retention",
            ),
            (
                "Top Growth Marketing",
                "new_customer_12m_spend_multiple",
                1.21,
                "12 เดือน 2025-2026",
                "ค่ากลาง 5 แบรนด์: ลูกค้าใหม่ใช้จ่าย 1.21 เท่าของ order แรกใน 12 เดือน (ใช้ตรวจเทียบเท่านั้น)",
                "https://topgrowthmarketing.com/dtc-ecommerce-benchmarks/returning-vs-new-customers/",
            ),
        ],
        columns=["source", "metric", "value", "period", "note", "source_url"],
    )
    _pfb = profit_benchmark_df.set_index("metric")["value"]
    PF_RETURN_RATE = float(_pfb["online_return_rate_pct"]) / 100
    PF_GROSS_MARGIN = float(_pfb["gross_margin_pct"]) / 100
    PF_SHIPPING_PCT = float(_pfb["shipping_pct_of_order_value"]) / 100
    PF_REPEAT_RATE = float(_pfb["repeat_purchase_rate_pct"]) / 100
    PF_EXPECTED_ORDERS = 1 / (1 - PF_REPEAT_RATE)
    for _need in ["orders_revenue_daily_df", "vat_fees_daily_df"]:
        if _need not in ns:
            raise NameError(f"run the steps that build {_need} first (orders, vat_fees)")
    _pf = orders_revenue_daily_df[["date", "channel", "orders", "revenue", "revenue_net"]].merge(
        vat_fees_daily_df[["date", "channel", "spend", "total_cost"]].rename(columns={"total_cost": "ad_total_cost"}),
        on=["date", "channel"],
        how="left",
        validate="one_to_one",
    )
    _pf["returns_value"] = (_pf["revenue_net"] * PF_RETURN_RATE).round(2)
    _pf["returned_orders"] = (_pf["orders"] * PF_RETURN_RATE).round(4)
    _pf["net_sales"] = (_pf["revenue_net"] - _pf["returns_value"]).round(2)
    _pf["cogs"] = (_pf["net_sales"] * (1 - PF_GROSS_MARGIN)).round(2)
    _pf["gross_margin"] = (_pf["net_sales"] - _pf["cogs"]).round(2)
    _pf["gross_margin_pct"] = PF_GROSS_MARGIN
    _pf["shipping_cost"] = (_pf["revenue_net"] * PF_SHIPPING_PCT).round(2)
    _pf["profit_before_ads"] = (_pf["gross_margin"] - _pf["shipping_cost"]).round(2)
    _pf["profit"] = (_pf["profit_before_ads"] - _pf["ad_total_cost"]).round(2)
    _pf["profit_margin_pct"] = (_pf["profit"] / _pf["revenue_net"].where(_pf["revenue_net"] > 0)).round(4)
    _pf["profit_per_order_before_ads"] = (_pf["profit_before_ads"] / _pf["orders"].where(_pf["orders"] > 0)).round(4)
    _pf["expected_orders_per_customer"] = round(PF_EXPECTED_ORDERS, 4)
    _pf["clv"] = (_pf["profit_per_order_before_ads"] * PF_EXPECTED_ORDERS).round(4)
    _pf["source_note"] = (
        "returns NRF 19.3%; GM Damodaran Retail(General) 33.18%; shipping Shippo 10%; repeat 18.8% BS&Co"
    )
    _pf["is_imputed"] = 1
    profit_daily_df = _pf.sort_values(["date", "channel"]).reset_index(drop=True)
    return {
        "profit_benchmark_df": profit_benchmark_df,
        "PF_RETURN_RATE": PF_RETURN_RATE,
        "PF_GROSS_MARGIN": PF_GROSS_MARGIN,
        "PF_SHIPPING_PCT": PF_SHIPPING_PCT,
        "PF_REPEAT_RATE": PF_REPEAT_RATE,
        "PF_EXPECTED_ORDERS": PF_EXPECTED_ORDERS,
        "profit_daily_df": profit_daily_df,
    }
