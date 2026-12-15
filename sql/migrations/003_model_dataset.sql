create table if not exists meta.model_dataset (
    build_id         bigint primary key,
    mart_table       text not null,
    created_at       timestamptz not null default now(),
    n_weeks          int,
    n_columns        int,
    n_features       int,
    week_min         date,
    week_max         date,
    split_weeks      jsonb,
    target_source    text,
    features         jsonb,
    params           jsonb,
    note             text
);
comment on table meta.model_dataset is 'One row per published model dataset (mart.mmm_model_weekly): features, target source and train-fitted transform params';

create table if not exists meta.model_feature (
    column_name         text primary key,
    ordinal             int,
    field_name          text not null,
    role                text,
    is_selected_feature boolean,
    dtype               text,
    unit_before         text,
    unit_model          text,
    transform           text,
    n_missing           int,
    n_unique            int,
    min_value           double precision,
    max_value           double precision,
    mean_train          double precision,
    sd_train            double precision,
    unit_check          text,
    build_id            bigint
);
comment on table meta.model_feature is 'Columns of the latest mart.mmm_model_weekly with units, transforms and train statistics';

create table if not exists meta.model_transform_log (
    row_id       int primary key,
    column_name  text,
    step         text,
    detail       text,
    build_id     bigint
);
comment on table meta.model_transform_log is 'Transform steps per column for the latest mart.mmm_model_weekly';

alter table meta.model_dataset enable row level security;
alter table meta.model_feature enable row level security;
alter table meta.model_transform_log enable row level security;

do $$
begin
    if to_regclass('model.training_run') is not null
       and not exists (select 1 from pg_constraint where conname = 'training_run_build_fk') then
        alter table model.training_run
            add constraint training_run_build_fk foreign key (build_id)
            references meta.model_dataset(build_id) on delete set null not valid;
    end if;
end $$;
