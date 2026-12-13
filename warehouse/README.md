# warehouse: ฐานข้อมูล Supabase (Postgres) แบบแบ่งชั้นสำหรับโปรเจกต์ MMM

ใช้ Supabase เป็นทั้งที่เก็บข้อมูลดิบและ warehouse ในตัว (ไม่มี warehouse แยก) โดยแยกเป็น schema ทีละชั้น
ถ้าชั้นไหนมีปัญหาแก้ได้เฉพาะชั้นนั้น แล้วสร้างชั้นถัดไปใหม่จากชั้นก่อนหน้า

## สถานะตอนนี้: ยังไม่ได้ clean / transform / เลือกฟีเจอร์ mart จึงว่างไว้

| ชั้น | ทำอะไรแล้ว | ยังไม่ได้ทำ |
|---|---|---|
| raw | เก็บตามที่ดึงมา ไม่แก้ค่า | (ตั้งใจไม่แก้) |
| staging | จัดหน่วยเวลา: รวมเป็นรายสัปดาห์ (เริ่มวันจันทร์) แตกข้อมูลรายเดือน/ปีเป็นรายวันก่อนรวม ไม่ใช้ค่าอนาคต | ยังไม่ได้ clean (outlier, ค่าว่าง, วันขาด) ไม่ได้ transform (log, scale, lag, adstock, saturation) |
| mart | **ยังว่าง** (ตาราง `mart.feature_weekly` ถูกกำหนดไว้แต่ไม่มีข้อมูล) | รอ EDA, feature selection, feature engineering ก่อน |

เหตุผล: ฐานข้อมูลนี้ออกแบบมาเพื่อ "เก็บและจัดระเบียบ" ข้อมูลก่อน การ clean / transform / เลือกฟีเจอร์ต้องทำหลังทำ EDA
(ใน Colab อ่านจาก `staging.wk_*`) แล้วค่อยเขียนผลลงชั้น mart โค้ดสร้าง mart ใน `03` ปิดไว้ด้วย `BUILD_MART = False`
เพราะเวอร์ชันที่มีให้เป็นเพียง "ต่อทุกคอลัมน์เข้าด้วยกัน" ไม่ใช่ชุดข้อมูลที่ผ่านการเลือกแล้ว

```
notebook (ads_survey.ipynb)          Supabase Storage: bucket raw-files (ไฟล์ต้นฉบับ xls/pdf/csv/SEC)
        │ 02_colab_load_raw.py               ▲
        ▼                                     │ 02 อัปโหลด + บันทึก sha256 ใน meta.raw_file
  raw      ตามที่ดึงมา ไม่แก้ค่า 1 ตัวแปร = 1 ตาราง + _load_id _row_num _extracted_at _is_synthetic
        │ 03_colab_build_staging_mart.py
        ▼
  staging  wk_<ตาราง raw>: รายสัปดาห์ (เริ่มวันจันทร์) จัดหน่วยเวลา/รวมตามกฎคอลัมน์ บันทึกกฎใน meta.staging_column
        │  ── EDA / clean / feature selection / feature engineering ทำที่นี่ (Colab) ──
        ▼
  mart     (ว่างไว้) ชุดข้อมูลเทรนที่เลือกแล้ว + v_mmm_train/valid/test
  meta     source, load_run, load_table, raw_column, raw_file, split_config, build_run, staging_table,
           staging_column, mart_feature, validation_run, validation_result, data_catalog_snapshot, anomaly_flag
```

| ไฟล์ | ทำอะไร | รันที่ไหน |
|---|---|---|
| `01_schema.sql` | สร้าง schema/ตาราง meta, ปฏิทินสัปดาห์ 2014-12-29..2026-12-28, split เริ่มต้น, ปิด Data API, เปิด RLS, สร้าง bucket `raw-files` รันซ้ำได้ไม่ลบข้อมูล | Supabase SQL Editor (หรือให้ 02 รันให้) |
| `02_colab_load_raw.py` | อ่าน `data_catalog_df` แล้วโหลดทุกตารางที่ลงทะเบียนเข้า `raw` ด้วย COPY ประเมินขนาดก่อนเขียน อัปโหลดไฟล์ต้นฉบับเข้า Storage | เซลล์สุดท้ายของ `ads_survey.ipynb` |
| `03_colab_build_staging_mart.py` | raw -> staging อ่านจาก Supabase อย่างเดียว ไม่ต้องรัน notebook ซ้ำ (ส่วน mart ปิดไว้ด้วย `BUILD_MART = False`) | Colab |
| `04_colab_validate.py` | ตรวจทุกชั้น บันทึกผลใน `meta.validation_result` | Colab (หลัง 02 และหลัง 03) |

## ลำดับการรัน

1. รัน `01_schema.sql` ครั้งเดียวใน SQL Editor
2. รัน notebook ให้ครบ รวมเซลล์ "Data catalog & anomaly flags" แล้วรัน `02` -> `04` (ตรวจ raw) -> `03` (สร้าง staging) -> `04` (ตรวจ raw + staging)
   จากนั้นทำ EDA / feature selection / feature engineering จาก `staging.wk_*` ก่อน แล้วค่อยสร้าง mart (ตั้ง `BUILD_MART = True` หรือเขียนโค้ด mart ใหม่ให้ใส่เฉพาะฟีเจอร์ที่เลือก)
3. โหลดใหม่เมื่อไหร่ก็รัน 02/03/04 ซ้ำได้ ค่าเริ่มต้น `RAW_MODE = "replace"` เก็บเฉพาะรอบล่าสุดใน raw
   (ประวัติจำนวนแถว/ผลรวม/schema ของทุกรอบอยู่ใน `meta.load_table`) เพราะ `append` ทำให้ขนาดเพิ่มเท่าตัวทุกรอบ

## สิ่งที่ผู้ใช้ต้องทำเอง (Claude ทำแทนไม่ได้)

1. สร้างโปรเจกต์ที่ [supabase.com/dashboard](https://supabase.com/dashboard) (Free plan) เลือก region ใกล้ไทย เช่น Singapore
2. ปุ่ม **Connect** > เลือก **Session pooler** คัดลอก URI (port 5432) ใส่รหัสผ่าน DB ถ้ารหัสมีอักขระพิเศษต้อง percent-encode
3. Colab > รูปกุญแจ (Secrets) เพิ่ม `SUPABASE_DB_URL` และเปิด Notebook access
   ถ้าจะเก็บไฟล์ต้นฉบับเข้า Storage เพิ่ม `SUPABASE_URL` และ `SUPABASE_SECRET_KEY` (Project Settings > API Keys, คีย์ `sb_secret_...`)
4. วางไฟล์ที่ดาวน์โหลดเอง (เช่น PDF ของ DAAT) ไว้ที่ `/content/raw_files/` ก่อนรัน 02 ถ้าต้องการเก็บต้นฉบับ
5. แก้ช่วง train/valid/test ได้ที่ `meta.split_config` (ค่าเริ่มต้น train 2015-2023, valid 2024, test 2025)

## ข้อเท็จจริงของ Supabase ที่ใช้ออกแบบ (ตรวจเมื่อ 2026-12-13)

- Free plan: DB 500 MB ต่อโปรเจกต์, Storage 1 GB, ไฟล์ละไม่เกิน 50 MB, 2 โปรเจกต์, **หยุดโปรเจกต์อัตโนมัติถ้าไม่มีการใช้งาน 1 สัปดาห์**, ไม่มี backup อัตโนมัติ ([pricing](https://supabase.com/pricing))
- ดิสก์ Free 2 GB ถ้าใช้ถึง 95% ฐานข้อมูลจะเป็น read-only WAL จากการโหลดก้อนใหญ่กินดิสก์ด้วย จึงแบ่ง COPY เป็นก้อน ([database size](https://supabase.com/docs/guides/platform/database-size))
- Direct connection เป็น IPv6 Colab ไม่มี IPv6 จึงต้องใช้ Session pooler (IPv4, port 5432) ซึ่งรองรับ `SET` และ COPY ([connecting](https://supabase.com/docs/guides/database/connecting-to-postgres))
- ตั้งแต่ปี 2026 ตารางใหม่ไม่ถูกเปิดให้ Data API อัตโนมัติ ([changelog](https://supabase.com/changelog/45329-breaking-change-tables-not-exposed-to-data-and-graphql-api-automatically)) งานนี้ใช้ Postgres ตรงเท่านั้น และ revoke `anon`/`authenticated` + เปิด RLS ทุกตารางไว้อีกชั้น
- คีย์ `sb_secret_...` ส่งใน header `apikey` ไม่ใช่ `Authorization: Bearer` ([API keys](https://supabase.com/docs/guides/api/api-keys))

## ขนาดที่วัดได้ (ทดสอบกับ Postgres 16 ในเครื่อง ด้วยข้อมูลจากโค้ด survey_raw_data)

ตารางที่ต้องเข้าเน็ต (Open-Meteo, Wikimedia, StatCounter, EPPO, PCD, Kaggle) ดึงในเครื่องทดสอบไม่ได้ จึงยังไม่อยู่ในตัวเลขนี้

| ส่วน | ขนาด |
|---|---|
| raw 58 ตาราง + meta 3 ตาราง | ~165 MB (ใหญ่สุด `product_category_daily` 54 MB, `experiment_unit_daily` 41 MB) |
| staging 37 ตาราง | ~25 MB |
| mart (ถ้าเปิด `BUILD_MART = True` ตอนนี้: `feature_weekly` 1.04 ล้านแถว 1,930 ฟีเจอร์ + `mmm_weekly` 573 x 899) | ~72 MB (ค่าเริ่มต้นปิดไว้ = 0 MB) |
| รวมทั้งฐาน (ค่าเริ่มต้น ไม่มี mart) | ~200 MB จาก 500 MB |

ถ้าใกล้เต็ม: ใส่ `experiment_unit_daily_df` ใน `SKIP_TABLES` ของ 02 (ข้อมูล lift test ไม่เข้า mart อยู่แล้ว)

## กฎของแต่ละชั้น

**raw**: ชื่อตาราง = ชื่อตัวแปรตัด `_df` (ยกเว้น `df` -> `pysimmmulator_daily`, `hol_df` -> `holidays_th`, weather `daily/hourly` -> `weather_*`, Kaggle `ds1[file.csv]` -> `kaggle_<owner>__<file>`)
ชื่อคอลัมน์เป็นตัวเล็กไม่มีอักขระพิเศษ ชื่อเดิมอยู่ใน `meta.raw_column.original_name`
ทุกแถวมี `_is_synthetic` (จริง/จำลอง) และ `_extracted_at` แหล่งข้อมูล URL วิธีได้มา อยู่ใน `meta.source` และ comment ของตาราง
ถ้าคอลัมน์เปลี่ยนจากรอบก่อน ตารางถูกสร้างใหม่และ `meta.load_table.schema_changed = true` (validate เตือน)

**staging**: ต้นทางรายวัน รวมเป็นสัปดาห์ด้วยกฎตามชื่อ/ชนิดคอลัมน์: flag 0/1 -> `max` + `<col>__days` (จำนวนวัน), อัตรา/ราคา/ค่าระดับ -> `mean`, ปริมาณ -> `sum`
ต้นทางรายเดือน/รายปี แตกเป็นรายวันก่อน: ปริมาณหารด้วยจำนวนวันของช่วง ค่าระดับใช้ค่าเดิมตั้งแต่วันที่ของแถวจนถึงแถวถัดไป
คอลัมน์วันที่แบบ as-of (เช่นประชากร ณ 31 ธ.ค.) ใช้ค่านั้นตั้งแต่วันนั้นไปข้างหน้าเท่านั้น ไม่ย้อนไปต้นปี
ตารางแบบ long (เช่นต่อ channel) เก็บคอลัมน์หมวดเป็นคีย์ (`meta.staging_table.category_keys`)
ตาราง benchmark/ไม่มีวันที่/irregular ไม่เข้า staging (เป็น prior ของการจำลอง) เหตุผลอยู่ใน `meta.staging_table.reason`
แก้กฎรายคอลัมน์ได้ที่ `AGG_OVERRIDES` ใน 03

**mart** (ปิดไว้ `BUILD_MART = False` รายละเอียดด้านล่างคือสิ่งที่โค้ดทำเมื่อเปิด ยังไม่ใช่ชุดที่เลือกฟีเจอร์แล้ว): เฉพาะสัปดาห์ที่ target ครบ 7 วัน (2015-01-05..2025-12-22, 573 สัปดาห์), `target_revenue` = ผลรวม `total_revenue` ของ PySiMMMulator
`mmm_weekly` เรียง target -> media (spend/impressions/clicks) -> ฟีเจอร์ข้อมูลจริง -> ฟีเจอร์จำลอง จำกัด 900 คอลัมน์ (Postgres จำกัดแถวละ ~8 KB)
ฟีเจอร์ที่ไม่ได้อยู่ในตารางกว้างยังอยู่ครบใน `mart.v_feature_weekly` ที่มาของทุกคอลัมน์อยู่ใน `meta.mart_feature`

## กันข้อมูลรั่ว (train/test leakage)

- staging/mart ไม่ scale ไม่เติมค่าว่าง ไม่ bfill ไม่ใช้หน้าต่างกึ่งกลาง และไม่ใช้สถิติทั้งชุด
- แบ่งตามเวลาใน `meta.split_config` (ไม่สุ่ม) validate ตรวจว่า train < valid < test และไม่ทับกัน
- การตัดฟีเจอร์ที่คงที่ออกจากตารางกว้างตัดสินจากช่วง train อย่างเดียว
- ในโน้ตบุ๊กโมเดล: fit scaler/imputer/feature selection ด้วย `mart.v_mmm_train` เท่านั้น แล้วค่อย transform valid/test

## validate ตรวจอะไรบ้าง

- raw: สถานะการโหลด, จำนวนแถวและผลรวม/จำนวน null ทุกคอลัมน์ตรงกับ DataFrame ใน notebook, schema drift, ธงจริง/จำลองครบทุกแถว, `_extracted_at` ของข้อมูลจริง, ตารางใน data catalog ที่ยังไม่ได้โหลด, คอลัมน์ว่างทั้งคอลัมน์, ค่าติดลบในคอลัมน์ที่ต้องไม่ติดลบ, ช่วงค่า (อุณหภูมิ, PM2.5, %, share), แถวซ้ำ, วันที่ขาด, วันที่อนาคต, จำนวน anomaly จาก notebook
- staging: สถานะ build, staging เก่ากว่า raw, week_start เป็นวันจันทร์, สัปดาห์ขาด, ผลรวมคอลัมน์ `sum`/`__days` เท่ากับ raw
- mart (ข้ามเป็น INFO ถ้ายังไม่ได้สร้าง): สัปดาห์ต่อเนื่อง, target ไม่ว่างและเป็นบวก, media ครบและไม่ติดลบ, target เท่ากับผลรวมใน raw, ทุกคอลัมน์มีที่มาใน meta, split, ฟีเจอร์ที่มีค่าเฉพาะหลังช่วง train, สัดส่วน null, จำนวนฟีเจอร์จริง/จำลอง
- ขนาดฐานข้อมูลเทียบ 500 MB

ทดสอบแล้วโดยแก้ข้อมูลใน DB ปลอมๆ (ลบ 1 แถว, แก้ 1 ค่าใน raw และ staging): validate จับได้ทั้ง 5 จุด

## สิ่งที่ validate เจอในข้อมูลปัจจุบัน

- `profit_daily.profit_margin_pct` เก็บเป็นอัตราส่วน (profit / revenue_net) ไม่ใช่ % และติดลบทุกวัน ต่ำสุด -5,693 (วันที่ revenue_net ใกล้ 0)
- `pm25_pcd_snapshot` ขาด 184 วัน (26 สัปดาห์ใน staging) ปล่อยว่างไว้ ไม่เติมค่าใน staging/mart
- หลายตารางจำลองมีคอลัมน์ที่ว่างทั้งคอลัมน์โดยตั้งใจ (เช่น `engagement_daily.saves`) validate แจ้งเป็น WARN
