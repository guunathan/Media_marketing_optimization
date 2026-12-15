# 01_data_collection

รายการข้อมูลดิบทั้ง 40 ชุดของโปรเจกต์ (เลขลำดับเดิมจาก Colab notebook `ads_survey.ipynb`) และตำแหน่งโค้ดปัจจุบัน

ข้อมูลจริงจากแหล่งสาธารณะอยู่ใน `mmo.ingestion` ส่วนข้อมูลจำลอง (PySiMMMulator และตารางโฆษณา/ยอดขายที่สร้างต่อจากผลจำลอง) อยู่ใน `mmo.simulation` ใน notebook รันตามลำดับนี้ (ชื่อตัวแปรเหมือนเดิมทุกตาราง):

```python
# 1) 01_kaggle_datasets.py (ยังเป็น cell เดิม)
from mmo.ingestion import collect
import mmo.simulation

globals().update(collect())      # ข้อมูลจริงสาธารณะ
mmo.simulation.run(globals())    # PySiMMMulator + 24 ขั้นตอนต่อจากผลจำลอง
# 2) 35_data_catalog_and_anomaly_flags.py และ 38_register_y_in_data_catalog.py (ยังเป็น cell เดิม)
```

ติดตั้งแพ็กเกจด้วย `pip install -e ".[collect]"` และตั้ง `META_CONTACT_EMAIL` (env, Colab Secrets หรือ `.env`) ก่อน เพราะ Meta CPM scaler ดึงตัวเลขจาก SEC ซึ่งต้องมีอีเมลใน User-Agent

| # | ข้อมูล | โค้ด |
|---|---|---|
| 00 | PySiMMMulator simulation (CONFIG เป็นบาท: CPM/CPC ไทยจาก Stackmatix, WordStream, Relevant Audience, AOV 500 บาท, CVR จาก MHI funnel; Meta CPM scaler, Google Search CPC scaler) | `mmo.simulation.simulator` |
| 01 | Kaggle datasets (7 sets) | `colab/01_data_collection/01_kaggle_datasets.py` |
| 02 | Thai holidays (holidays library) | `mmo.ingestion.holidays_th` |
| 03 | Weather (Open-Meteo, Bangkok) | `mmo.ingestion.weather` |
| 04 | Thai festival calendar (weekly) | `mmo.ingestion.festival` |
| 05 | Thai school term calendar (สพฐ.) weekly, 2015-01-01 -> today | `mmo.ingestion.school_terms` |
| 06 | Thai payday calendar (daily + weekly) | `mmo.ingestion.payday` |
| 07 | Monthly campaign launch calendar (daily + weekly) | `mmo.simulation.campaign_launch` |
| 08 | Ad account structure (account / campaign / adset / ad) | `mmo.simulation.ad_accounts` |
| 09 | Campaign settings by channel rule (objective / funnel / bidding) | `mmo.simulation.campaign_settings` |
| 10 | Campaign budget & settings from PySiMMMulator spend | `mmo.simulation.campaign_budget` |
| 11 | Clicks & CPC for Facebook / Instagram / TikTok / YouTube (WordStream CTR) | `mmo.simulation.clicks_cpc` |
| 12 | Planned budget & budget utilization (flat plan = yearly spend / 12) | `mmo.simulation.budget_plan` |
| 13 | Cost metrics: CPA / cost per lead / CPV / cost per install | `mmo.simulation.cost_metrics` |
| 14 | VAT & fees + creative production cost (VAT rule + creative % of spend) | `mmo.simulation.vat_fees` |
| 15 | Reach & frequency from Thai ad audience size (reach curve) | `mmo.simulation.reach_frequency` |
| 16 | Viewable impressions, device type & OS (StatCounter Thailand + WordStream viewability) | `mmo.simulation.viewability` |
| 17 | Link clicks, all clicks & landing page views (public ratios) | `mmo.simulation.click_types` |
| 18 | Engagement: likes / comments / shares (Metricool paid rate + Socialinsider mix) | `mmo.simulation.engagement` |
| 19 | Funnel events: add to cart / initiate checkout (MHI Meta funnel rates) | `mmo.simulation.funnel` |
| 20 | Conversion value, ROAS & click/view-through split (sim + public split) | `mmo.simulation.conversion_value` |
| 21 | Orders, units, AOV, revenue_net & new vs returning customers (sim + public ratios) | `mmo.simulation.orders` |
| 22 | COGS, gross margin, shipping, returns, profit & CLV (public benchmark rates) | `mmo.simulation.profit` |
| 23 | Sales channel & product category mix (ECDB Thailand 2025 category revenue) | `mmo.simulation.sales_mix` |
| 24 | Population by province (DOPA registered population, yearly 2015-2025) | `mmo.ingestion.population` |
| 25 | Promotion calendar: double dates, payday sale, Black Friday (rule + public discount) | `mmo.simulation.promotions` |
| 26 | Branded search proxy: Wikipedia pageviews of Shopee & Lazada (Wikimedia API, daily) | `mmo.ingestion.wikipedia` |
| 27 | Owned media calendar: organic posts, email, LINE OA, SMS/push (rule only) | `mmo.simulation.owned_media` |
| 28 | Competitor & category interest: Wikipedia pageviews (Shopee / Lazada / TikTok Shop / JD Central / Temu + e-commerce category) | `mmo.ingestion.wikipedia` |
| 29 | Competitor promo, competitor price & share of voice (marketplace rule + DAAT/Kantar Thai digital ad spend) | `mmo.simulation.competitor_promo` |
| 30 | Fuel price: Bangkok retail petroleum prices (EPPO Table 9, monthly → daily) | `mmo.ingestion.fuel_price` |
| 31 | PM2.5: Bangkok & vicinity daily (PCD stations 2015–2024 + Open-Meteo Air Quality 2022-08 →) | `mmo.ingestion.pm25` |
| 32 | General online interest proxy: Thai Wikipedia daily pageviews (whole site, Wikimedia API) | `mmo.ingestion.wikipedia` |
| 33 | Event flags: government stimulus, major events & platform changes (real dates, 2015–2025) | `mmo.ingestion.event_flags` |
| 34 | Lift experiments: geo holdout & conversion lift (simulated from PySiMMMulator, 2015–2025; เลือกฐานรายได้ได้ `LX_REVENUE_BASE` = auto / calibrated / sim) | `mmo.simulation.lift_experiments` |
| 35 | Data catalog & anomaly flags (data_source / extracted_at / api_version / is_imputed / is_synthetic / anomaly_flag) | `colab/01_data_collection/35_data_catalog_and_anomaly_flags.py` |
| 36 | Config check: ROAS เทียบ benchmark, conversions เทียบ funnel (MHI / WordStream), กำไรตามจริง (THB CONFIG) | `mmo.simulation.config_check` |
| 37 | Target y แผน B: baseline revenue ปรับเทียบจากหลักฐานสาธารณะ (e-Conomy SEA, Criteo 11.11, Priceza ช่วงโควิด) ยอดจากโฆษณาใช้ของ sim เดิม + ตรวจ y ใหม่ | `mmo.simulation.target_y` |
| 38 | ลงทะเบียนตาราง y แผน B (y_calibrated_daily / y_true_control_effects / y_calibration_targets) ใน data_catalog_df เพื่อโหลดเข้า Supabase | `colab/01_data_collection/38_register_y_in_data_catalog.py` |
| 39 | สร้าง lift test ใหม่บน y แผน B (หน่วยทดลองชุดเดิม, ผลจริง true_* ไม่เปลี่ยน) | `mmo.simulation.lift_on_target_y` |
