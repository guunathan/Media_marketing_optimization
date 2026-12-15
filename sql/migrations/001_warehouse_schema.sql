create schema if not exists meta;
create schema if not exists raw;
create schema if not exists staging;
create schema if not exists mart;

comment on schema raw     is 'ข้อมูลดิบจาก notebook ตามที่ดึงมา ไม่แก้ค่า (สร้างตารางโดย 02_colab_load_raw.py)';
comment on schema staging is 'ข้อมูลที่ทำความสะอาด/จัดหน่วย/รวมรายสัปดาห์แล้ว สร้างจาก raw เท่านั้น';
comment on schema mart    is 'ชุดข้อมูลพร้อมเทรน MMM รายสัปดาห์ สร้างจาก staging เท่านั้น (ว่างไว้จนกว่าจะทำ EDA/feature selection)';
comment on schema meta    is 'ทะเบียนแหล่งข้อมูล ประวัติโหลด ผล validate และการแบ่ง train/test';

create table if not exists meta.source (
    source_key          text primary key,
    notebook_var        text not null,
    notebook_section    text,
    data_source         text,
    source_url          text,
    method              text,
    api_version         text,
    is_synthetic        boolean,
    data_class          text generated always as (
                            case when is_synthetic is null then 'unknown'
                                 when is_synthetic then 'simulated' else 'real' end) stored,
    grain               text,
    date_col            text,
    extracted_at        timestamptz,
    extracted_at_basis  text,
    registered          boolean not null default true,
    updated_at          timestamptz not null default now()
);

create table if not exists meta.load_run (
    load_id         bigint generated always as identity primary key,
    started_at      timestamptz not null default now(),
    finished_at     timestamptz,
    status          text not null default 'running'
                    check (status in ('running', 'success', 'partial', 'failed')),
    raw_mode        text,
    runtime_info    jsonb,
    n_tables        int,
    n_loaded        int,
    n_failed        int,
    notes           text
);

create table if not exists meta.load_table (
    load_id             bigint not null references meta.load_run(load_id) on delete cascade,
    schema_name         text not null,
    table_name          text not null,
    source_key          text,
    status              text not null check (status in ('loaded', 'skipped', 'failed')),
    rows_notebook       bigint,
    rows_loaded         bigint,
    n_cols              int,
    schema_hash         text,
    schema_changed      boolean,
    fingerprint         jsonb,
    date_min            timestamp,
    date_max            timestamp,
    est_mb              numeric,
    duration_s          numeric,
    error               text,
    loaded_at           timestamptz not null default now(),
    primary key (load_id, schema_name, table_name)
);

create table if not exists meta.raw_column (
    source_key      text not null,
    column_name     text not null,
    original_name   text not null,
    pg_type         text not null,
    ordinal         int not null,
    first_load_id   bigint,
    last_load_id    bigint,
    primary key (source_key, column_name)
);

create table if not exists meta.raw_file (
    file_id         bigint generated always as identity primary key,
    bucket          text not null default 'raw-files',
    object_path     text not null,
    source_key      text,
    original_name   text not null,
    sha256          text not null unique,
    bytes           bigint not null,
    content_type    text,
    original_url    text,
    load_id         bigint references meta.load_run(load_id) on delete set null,
    uploaded_at     timestamptz not null default now(),
    unique (bucket, object_path)
);

create table if not exists meta.split_config (
    split_name      text primary key check (split_name in ('train', 'valid', 'test')),
    start_week      date not null,
    end_week        date not null,
    note            text,
    check (start_week <= end_week),
    check (extract(isodow from start_week) = 1 and extract(isodow from end_week) = 1)
);
insert into meta.split_config (split_name, start_week, end_week, note) values
    ('train', date '2015-01-05', date '2023-12-25', 'ค่าเริ่มต้น: 2015-2023 (ผู้ใช้แก้ได้)'),
    ('valid', date '2024-01-01', date '2024-12-30', 'ค่าเริ่มต้น: ปี 2024'),
    ('test',  date '2025-01-06', date '2025-12-22', 'ค่าเริ่มต้น: ปี 2025 ห้ามใช้ตอน fit')
on conflict (split_name) do nothing;

create table if not exists meta.build_run (
    build_id        bigint generated always as identity primary key,
    layer           text not null check (layer in ('staging', 'mart')),
    started_at      timestamptz not null default now(),
    finished_at     timestamptz,
    status          text not null default 'running'
                    check (status in ('running', 'success', 'partial', 'failed')),
    source_load_id  bigint,
    n_tables        int,
    n_failed        int,
    notes           text
);

create table if not exists meta.staging_column (
    staging_table   text not null,
    column_name     text not null,
    source_table    text not null,
    source_column   text,
    agg             text not null,
    rule_reason     text,
    build_id        bigint,
    primary key (staging_table, column_name)
);

create table if not exists meta.staging_table (
    staging_table   text primary key,
    source_table    text not null,
    source_grain    text,
    status          text not null check (status in ('built', 'skipped', 'failed')),
    reason          text,
    category_keys   text[],
    n_rows          bigint,
    week_min        date,
    week_max        date,
    is_synthetic    boolean,
    build_id        bigint,
    built_at        timestamptz not null default now()
);

create table if not exists meta.mart_feature (
    feature_id      int primary key,
    feature         text not null unique,
    wide_column     text,
    staging_table   text not null,
    source_table    text not null,
    source_column   text not null,
    agg             text,
    category        text,
    is_synthetic    boolean,
    method          text,
    role            text not null default 'feature'
                    check (role in ('target', 'media', 'feature')),
    build_id        bigint
);

create table if not exists meta.validation_run (
    validation_id   bigint generated always as identity primary key,
    started_at      timestamptz not null default now(),
    finished_at     timestamptz,
    scope           text,
    n_checks        int,
    n_error         int,
    n_warn          int,
    status          text
);

create table if not exists meta.validation_result (
    result_id       bigint generated always as identity primary key,
    validation_id   bigint not null references meta.validation_run(validation_id) on delete cascade,
    layer           text not null,
    table_name      text not null,
    check_name      text not null,
    severity        text not null check (severity in ('ERROR', 'WARN', 'INFO')),
    passed          boolean not null,
    observed        text,
    expected        text,
    details         jsonb,
    checked_at      timestamptz not null default now()
);
create index if not exists validation_result_run_idx on meta.validation_result (validation_id, passed);

create table if not exists staging.calendar_week (
    week_start      date primary key check (extract(isodow from week_start) = 1),
    week_end        date not null,
    iso_year        int not null,
    iso_week        int not null,
    year            int not null,
    month           int not null,
    quarter         int not null
);
insert into staging.calendar_week (week_start, week_end, iso_year, iso_week, year, month, quarter)
select d::date,
       (d + interval '6 day')::date,
       extract(isoyear from d)::int,
       extract(week from d)::int,
       extract(year from d + interval '3 day')::int,
       extract(month from d + interval '3 day')::int,
       extract(quarter from d + interval '3 day')::int
from generate_series(date '2014-12-29', date '2026-12-28', interval '7 day') as g(d)
on conflict (week_start) do nothing;

create table if not exists mart.feature_weekly (
    feature_id      int not null,
    week_start      date not null,
    value           double precision not null,
    primary key (feature_id, week_start)
);

create or replace view mart.v_feature_weekly as
select f.feature, w.week_start, w.value, f.role, f.is_synthetic, f.source_table, f.source_column, f.agg, f.category
from mart.feature_weekly w
join meta.mart_feature f using (feature_id);

create or replace view meta.v_latest_load as
select distinct on (lt.schema_name, lt.table_name)
       lt.*, s.is_synthetic, s.data_class, s.method, s.grain
from meta.load_table lt
left join meta.source s on s.source_key = lt.source_key
where lt.status = 'loaded'
order by lt.schema_name, lt.table_name, lt.load_id desc;

create or replace view meta.v_validation_latest as
select r.*
from meta.validation_result r
where r.validation_id = (select max(validation_id) from meta.validation_run where finished_at is not null)
order by (r.severity = 'ERROR') desc, r.passed, r.layer, r.table_name, r.check_name;

create or replace view meta.v_table_size as
select n.nspname as schema_name,
       c.relname as table_name,
       pg_total_relation_size(c.oid) as total_bytes,
       pg_size_pretty(pg_total_relation_size(c.oid)) as total_size,
       c.reltuples::bigint as approx_rows
from pg_class c
join pg_namespace n on n.oid = c.relnamespace
where c.relkind in ('r', 'p', 'm') and n.nspname in ('meta', 'raw', 'staging', 'mart')
order by total_bytes desc;

create or replace view meta.v_split_week as
select cw.week_start, sc.split_name
from staging.calendar_week cw
left join meta.split_config sc on cw.week_start between sc.start_week and sc.end_week;

do $$
declare r text; s text;
begin
    foreach r in array array['anon', 'authenticated'] loop
        if exists (select 1 from pg_roles where rolname = r) then
            foreach s in array array['meta', 'raw', 'staging', 'mart'] loop
                execute format('revoke all on schema %I from %I', s, r);
                execute format('revoke all on all tables in schema %I from %I', s, r);
                execute format('alter default privileges in schema %I revoke all on tables from %I', s, r);
            end loop;
        end if;
    end loop;
end $$;

do $$
declare t record;
begin
    for t in select schemaname, tablename from pg_tables
             where schemaname in ('meta', 'raw', 'staging', 'mart') loop
        execute format('alter table %I.%I enable row level security', t.schemaname, t.tablename);
    end loop;
end $$;

do $$
begin
    if exists (select 1 from information_schema.tables
               where table_schema = 'storage' and table_name = 'buckets') then
        insert into storage.buckets (id, name, public, file_size_limit)
        values ('raw-files', 'raw-files', false, 52428800)
        on conflict (id) do nothing;
    end if;
end $$;
