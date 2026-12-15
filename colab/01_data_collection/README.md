# 01_data_collection

โค้ดจาก Colab notebook `ads_survey.ipynb` (อัปเดตล่าสุด 15 ธ.ค. 2026) รันตามลำดับเลขไฟล์

ติดตั้งแพ็กเกจด้วย `pip install -e ".[collect]"` ก่อน และใส่อีเมลของผู้ใช้เองใน `META_CONTACT_EMAIL` ก่อนดึงข้อมูลจาก SEC

| ไฟล์ | ข้อมูลในไฟล์นี้ |
|---|---|
| `00_pysimmmulator_simulation.py` | PySiMMMulator simulation (CONFIG เป็นบาท: CPM/CPC ไทยจาก Stackmatix, WordStream, Relevant Audience, AOV 500 บาท, CVR จาก MHI funnel; Meta CPM scaler, Google Search CPC scaler) |
| `01_kaggle_datasets.py` | Kaggle datasets (7 sets) |
| `02_holidays_thailand.py` | Thai holidays (holidays library) |
| `03_weather_open_meteo.py` | Weather (Open-Meteo, Bangkok) |
| `04_thai_festival_calendar.py` | Thai festival calendar (weekly) |
| `05_thai_school_term_calendar.py` | Thai school term calendar (สพฐ.) weekly, 2015-01-01 -> today |
| `06_thai_payday_calendar.py` | Thai payday calendar (daily + weekly) |
| `07_monthly_campaign_launch_calendar.py` | Monthly campaign launch calendar (daily + weekly) |
| `08_ad_account_structure.py` | Ad account structure (account / campaign / adset / ad) |
| `09_campaign_settings_by_channel_rule.py` | Campaign settings by channel rule (objective / funnel / bidding) |
| `10_campaign_budget_and_settings_from_pysimmmulator.py` | Campaign budget & settings from PySiMMMulator spend |
| `11_clicks_and_cpc_for_facebook_instagram.py` | Clicks & CPC for Facebook / Instagram / TikTok / YouTube (WordStream CTR) |
| `12_planned_budget_and_budget_utilization.py` | Planned budget & budget utilization (flat plan = yearly spend / 12) |
| `13_cost_metrics.py` | Cost metrics: CPA / cost per lead / CPV / cost per install |
| `14_vat_and_fees_creative_production_cost.py` | VAT & fees + creative production cost (VAT rule + creative % of spend) |
| `15_reach_and_frequency_from_thai_ad.py` | Reach & frequency from Thai ad audience size (reach curve) |
| `16_viewable_impressions_device_type_and_os.py` | Viewable impressions, device type & OS (StatCounter Thailand + WordStream viewability) |
| `17_link_clicks_all_clicks_and_landing.py` | Link clicks, all clicks & landing page views (public ratios) |
| `18_engagement.py` | Engagement: likes / comments / shares (Metricool paid rate + Socialinsider mix) |
| `19_funnel_events.py` | Funnel events: add to cart / initiate checkout (MHI Meta funnel rates) |
| `20_conversion_value_roas_and_click_view.py` | Conversion value, ROAS & click/view-through split (sim + public split) |
| `21_orders_units_aov_revenue_net_and.py` | Orders, units, AOV, revenue_net & new vs returning customers (sim + public ratios) |
| `22_cogs_gross_margin_shipping_returns_profit.py` | COGS, gross margin, shipping, returns, profit & CLV (public benchmark rates) |
| `23_sales_channel_and_product_category_mix.py` | Sales channel & product category mix (ECDB Thailand 2025 category revenue) |
| `24_population_by_province.py` | Population by province (DOPA registered population, yearly 2015-2025) |
| `25_promotion_calendar.py` | Promotion calendar: double dates, payday sale, Black Friday (rule + public discount) |
| `26_branded_search_proxy.py` | Branded search proxy: Wikipedia pageviews of Shopee & Lazada (Wikimedia API, daily) |
| `27_owned_media_calendar.py` | Owned media calendar: organic posts, email, LINE OA, SMS/push (rule only) |
| `28_competitor_and_category_interest.py` | Competitor & category interest: Wikipedia pageviews (Shopee / Lazada / TikTok Shop / JD Central / Temu + e-commerce category) |
| `29_competitor_promo_competitor_price_and_share.py` | Competitor promo, competitor price & share of voice (marketplace rule + DAAT/Kantar Thai digital ad spend) |
| `30_fuel_price.py` | Fuel price: Bangkok retail petroleum prices (EPPO Table 9, monthly → daily) |
| `31_pm2_5.py` | PM2.5: Bangkok & vicinity daily (PCD stations 2015–2024 + Open-Meteo Air Quality 2022-08 →) |
| `32_general_online_interest_proxy.py` | General online interest proxy: Thai Wikipedia daily pageviews (whole site, Wikimedia API) |
| `33_event_flags.py` | Event flags: government stimulus, major events & platform changes (real dates, 2015–2025) |
| `34_lift_experiments.py` | Lift experiments: geo holdout & conversion lift (simulated from PySiMMMulator, 2015–2025; เลือกฐานรายได้ได้ `LX_REVENUE_BASE` = auto / calibrated / sim) |
| `35_data_catalog_and_anomaly_flags.py` | Data catalog & anomaly flags (data_source / extracted_at / api_version / is_imputed / is_synthetic / anomaly_flag) |
| `36_config_check_roas_conversions_profit.py` | Config check: ROAS เทียบ benchmark, conversions เทียบ funnel (MHI / WordStream), กำไรตามจริง (THB CONFIG) |
| `37_target_y_calibrated_baseline.py` | Target y แผน B: baseline revenue ปรับเทียบจากหลักฐานสาธารณะ (e-Conomy SEA, Criteo 11.11, Priceza ช่วงโควิด) ยอดจากโฆษณาใช้ของ sim เดิม + ตรวจ y ใหม่ |
| `38_register_y_in_data_catalog.py` | ลงทะเบียนตาราง y แผน B (y_calibrated_daily / y_true_control_effects / y_calibration_targets) ใน data_catalog_df เพื่อโหลดเข้า Supabase |
| `39_lift_experiments_on_y_plan_b.py` | สร้าง lift test ใหม่บน y แผน B (หน่วยทดลองชุดเดิม, ผลจริง true_* ไม่เปลี่ยน) |
