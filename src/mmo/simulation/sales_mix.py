from __future__ import annotations

import numpy as np
import pandas as pd

PC_TOTAL_2025_USD_M = 32476.0


def build(ns: dict) -> dict:
    orders_revenue_daily_df = ns.get("orders_revenue_daily_df")
    _pc_url = "https://ecdb.com/resources/sample-data/market/th/"
    thai_ecom_category_df = pd.DataFrame(
        [
            ("Electronics", 7835.0, "electronics", "Consumer Electronics 69%"),
            ("Fashion", 6309.0, "fashion", "Apparel 53%; รวม Footwear 1,637 + Bags & Accessories 1,332"),
            ("Furniture", 2484.0, "furniture", "Home & Living 59%"),
            ("DIY", 2448.0, "diy", "Vehicle Parts 42% (= 1,026); ถือว่ารวม Garden 499"),
            ("Care Products", 2406.0, "care-products", "Personal Care 1,426 + Health Care 722 + Household Care 259"),
            ("Food", 2262.0, "food", "Fresh Food 51%"),
            ("Media", 2051.0, "media", "Books, eBooks & Audiobooks 81%"),
            ("Sports Equipment", 1000.0, "sports-equipment", "Individual Sports 60%"),
            ("Stationery, Crafts & Art Supplies", 838.0, "stationery-crafts-art-supplies", ""),
            ("Beverages", 819.0, "beverages", "Non-Alcoholic Beverages 100%"),
            ("Toys", 643.0, "toys", ""),
            ("Pet Supplies", 630.0, "pet-supplies", "Cat Supplies 46%"),
            ("Flowers & Gifts", 203.0, "flowers-gifts", ""),
        ],
        columns=["product_category", "revenue_2025_usd_m", "slug", "note"],
    )
    thai_ecom_category_df["source_url"] = _pc_url + thai_ecom_category_df.pop("slug")
    _pc_other = PC_TOTAL_2025_USD_M - thai_ecom_category_df["revenue_2025_usd_m"].sum()
    thai_ecom_category_df = pd.concat(
        [
            thai_ecom_category_df,
            pd.DataFrame(
                [
                    {
                        "product_category": "Other (unlisted)",
                        "revenue_2025_usd_m": round(_pc_other, 1),
                        "note": f"ตลาดรวม {PC_TOTAL_2025_USD_M:,.0f} - ผลรวม 13 หมวดที่เปิดดูได้",
                        "source_url": _pc_url + "all",
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    thai_ecom_category_df["revenue_share"] = (thai_ecom_category_df["revenue_2025_usd_m"] / PC_TOTAL_2025_USD_M).round(
        6
    )
    thai_ecom_category_df["year"] = 2025
    if "orders_revenue_daily_df" not in ns:
        raise NameError("run the orders step first")
    _pcb = orders_revenue_daily_df[["date", "channel", "orders", "revenue"]]
    _pcm = thai_ecom_category_df[["product_category", "revenue_share"]]
    _pc = _pcb.merge(_pcm, how="cross")
    _pc["orders"] = (_pc["orders"] * _pc["revenue_share"]).round(4)
    _pc["revenue"] = (_pc["revenue"] * _pc["revenue_share"]).round(2)
    _pc["sales_channel"] = "online_store"
    _pc["sku"] = np.nan
    _pc["stock_level"] = np.nan
    _pc["missing_note"] = "sku/stock_level: NEEDS_REAL_BACKEND"
    _pc["share_source"] = "ECDB_TH_2025_STATIC"
    _pc["is_imputed"] = 1
    product_category_daily_df = _pc.sort_values(["date", "channel", "product_category"]).reset_index(drop=True)
    return {
        "PC_TOTAL_2025_USD_M": PC_TOTAL_2025_USD_M,
        "thai_ecom_category_df": thai_ecom_category_df,
        "product_category_daily_df": product_category_daily_df,
    }
