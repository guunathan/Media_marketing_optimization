create schema if not exists model;
comment on schema model is 'ผลลัพธ์ของโมเดล MMM (การ train, ค่าวัดผล, ROI) และผล budget optimizer ; ไฟล์โมเดลอยู่ใน Storage bucket model-files';

create table if not exists model.training_run (
    run_id              bigint generated always as identity primary key,
    run_signature       text not null unique,
    run_group           text,
    created_at          timestamptz not null default now(),
    model_name          text not null,
    feature_set         text not null,
    n_features          int,
    features            jsonb,
    build_id            bigint,
    mart_table          text,
    train_weeks         daterange,
    valid_weeks         daterange,
    test_weeks          daterange,
    link                text,
    sampler_config      jsonb,
    n_lift_tests        int,
    rhat_max            double precision,
    divergences         int,
    ess_bulk_min        double precision,
    converged           boolean,
    budget_eligible     boolean,
    selected_as         text[],
    fit_sec             double precision,
    model_file_bucket   text,
    model_file_path     text,
    model_file_bytes    bigint,
    model_file_sha256   text,
    model_file_note     text,
    lib_versions        jsonb,
    notebook_url        text,
    notes               text
);
create index if not exists training_run_model_idx on model.training_run (model_name, feature_set, created_at desc);
comment on table model.training_run is 'การ train โมเดล 1 ตัว x ชุดฟีเจอร์ 1 ชุด ; ไฟล์ .nc อยู่ที่ Storage (model_file_bucket/model_file_path)';

do $$
begin
    if to_regclass('meta.model_dataset') is not null
       and not exists (select 1 from pg_constraint where conname = 'training_run_build_fk') then
        alter table model.training_run
            add constraint training_run_build_fk foreign key (build_id)
            references meta.model_dataset(build_id) on delete set null;
    end if;
end $$;

create table if not exists model.metric (
    run_id      bigint not null references model.training_run(run_id) on delete cascade,
    split       text not null,
    metric      text not null,
    value       double precision,
    primary key (run_id, split, metric)
);
comment on table model.metric is 'ค่าวัดผลต่อการ train ต่อ split ; ROI_MAE และ total_ads_contrib_vs_true อยู่ใน split ของช่วงที่คิด ROI (ปกติ train)';

create table if not exists model.channel_roi (
    run_id              bigint not null references model.training_run(run_id) on delete cascade,
    channel             text not null,
    roi_window          text not null,
    spend_thb           double precision,
    contribution_thb    double precision,
    model_roi           double precision,
    roi_p05             double precision,
    roi_p95             double precision,
    true_roi            double precision,
    abs_err             double precision,
    primary key (run_id, channel)
);

create table if not exists model.weekly_prediction (
    run_id      bigint not null references model.training_run(run_id) on delete cascade,
    week_start  date not null,
    split       text not null,
    y_thb       double precision,
    pred_thb    double precision,
    primary key (run_id, week_start)
);

create table if not exists model.optimizer_run (
    opt_id          bigint generated always as identity primary key,
    opt_signature   text not null unique,
    run_id          bigint references model.training_run(run_id) on delete set null,
    created_at      timestamptz not null default now(),
    champion        text not null,
    rule_metric     text,
    select_window   text,
    report_window   text,
    plan_window     text,
    plan_budget_thb bigint,
    bounds_mult     double precision[],
    truth_check     jsonb,
    config          jsonb,
    notes           text
);

create table if not exists model.optimizer_result (
    opt_id                      bigint not null references model.optimizer_run(opt_id) on delete cascade,
    window_name                 text not null,
    method                      text not null,
    budget_thb                  double precision,
    model_rev_mean              double precision,
    model_rev_p10               double precision,
    model_rev_p90               double precision,
    model_lift_thb              double precision,
    model_lift_pct              double precision,
    model_prob_beats_current    double precision,
    true_rev                    double precision,
    true_lift_thb               double precision,
    true_lift_pct               double precision,
    true_roi                    double precision,
    pct_of_oracle_gain          double precision,
    eligible                    boolean,
    is_champion                 boolean not null default false,
    sec                         double precision,
    primary key (opt_id, window_name, method)
);

create table if not exists model.budget_allocation (
    opt_id              bigint not null references model.optimizer_run(opt_id) on delete cascade,
    window_name         text not null,
    method              text not null,
    channel             text not null,
    budget_thb          double precision not null,
    share               double precision,
    current_thb         double precision,
    change_pct          double precision,
    model_roi_at_plan   double precision,
    true_roi_at_plan    double precision,
    primary key (opt_id, window_name, method, channel)
);
comment on table model.budget_allocation is 'งบต่อช่องทาง (บาท) ของทุกวิธีจัดงบ ; window_name = final_plan คือแผนสุดท้ายของ champion (ปัดเป็นบาทเต็มรวมเท่างบพอดี)';

create or replace view model.v_final_plan as
select o.opt_id, o.created_at, r.model_name, r.feature_set, o.champion, o.plan_window,
       a.channel, a.budget_thb, a.share, a.current_thb, a.change_pct, a.model_roi_at_plan, a.true_roi_at_plan
from model.optimizer_run o
join model.budget_allocation a on a.opt_id = o.opt_id and a.window_name = 'final_plan'
left join model.training_run r on r.run_id = o.run_id
where o.opt_id = (select max(opt_id) from model.optimizer_run);

do $$
declare r text;
begin
    foreach r in array array['anon', 'authenticated'] loop
        if exists (select 1 from pg_roles where rolname = r) then
            execute format('revoke all on schema model from %I', r);
            execute format('revoke all on all tables in schema model from %I', r);
            execute format('alter default privileges in schema model revoke all on tables from %I', r);
        end if;
    end loop;
end $$;

do $$
declare t record;
begin
    for t in select schemaname, tablename from pg_tables where schemaname = 'model' loop
        execute format('alter table %I.%I enable row level security', t.schemaname, t.tablename);
    end loop;
end $$;

do $$
begin
    if to_regclass('storage.buckets') is not null then
        insert into storage.buckets (id, name, public, file_size_limit)
        values ('model-files', 'model-files', false, 52428800)
        on conflict (id) do nothing;
    end if;
end $$;

select table_name, table_type from information_schema.tables where table_schema = 'model' order by table_type, table_name;
