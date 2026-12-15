import os, re, json, time, hashlib, platform, warnings
from datetime import datetime, timezone
from urllib.parse import quote
import numpy as np
import pandas as pd
import requests
import psycopg
from psycopg.types.range import Range
from psycopg.types.json import Jsonb

MS_NOTEBOOK_URL = "https://colab.research.google.com/drive/1Ae0gDKqDOX7k6qgHpmeyIV7y9G53Y5Df"
MS_BUCKET = "model-files"
MS_SAVE_MODEL_FILE = True
MS_FILE_KEYS = None
MS_MAX_FILE_MB = 48
MS_LOCAL_DIR = os.environ.get("MS_LOCAL_DIR", "/content/model_files")
MS_SAVE_PREDICTIONS = True
MS_NOTES = ""

def _ms_secret(name, required=True):
    val = None
    try:
        from google.colab import userdata
        try:
            val = userdata.get(name)
        except Exception:
            val = None
    except ImportError:
        pass
    val = val or os.environ.get(name)
    if required and not val:
        raise RuntimeError(f"ไม่พบ secret {name}: ตั้งใน Colab Secrets และเปิด Notebook access")
    return val

def _ms_f(x):
    if x is None:
        return None
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    try:
        v = float(x)
    except (TypeError, ValueError):
        return x
    return v if np.isfinite(v) else None

def _ms_b(x):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return None
    try:
        if pd.isna(x):
            return None
    except (TypeError, ValueError):
        pass
    return bool(x)

def _ms_json(o):
    return json.loads(json.dumps(o, default=lambda v: _ms_f(v) if isinstance(v, (np.generic, float)) else str(v)))

def _ms_md5(o):
    return hashlib.md5(json.dumps(_ms_json(o), sort_keys=True).encode()).hexdigest()

def _ms_storage_headers():
    url, key = _ms_secret("SUPABASE_URL", False), _ms_secret("SUPABASE_SECRET_KEY", False)
    if not (url and key):
        return None, None
    h = {"apikey": key}
    if key.startswith("eyJ"):
        h["Authorization"] = f"Bearer {key}"
    return url.rstrip("/"), h

_g = globals()
if "mm_leaderboard_df" not in _g or "mm_models" not in _g:
    raise RuntimeError("ไม่พบ mm_leaderboard_df / mm_models: รัน cell โมเดล (cell 3) ใน runtime นี้ก่อน")
_ms_t0 = time.time()
_ms_group = _g.get("_ms_group") or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
_ms_versions = {"python": platform.python_version()}
for _lib in ("pymc", "pymc_marketing", "arviz", "numpy", "pandas"):
    try:
        _ms_versions[_lib] = __import__(_lib).__version__
    except Exception:
        pass

_ms_idx = mm_df.index

def _ms_range(mask):
    w = _ms_idx[np.asarray(mask, dtype=bool)]
    return Range(w.min().date(), w.max().date(), "[]") if len(w) else None

_ms_tr, _ms_va, _ms_te = (_g.get(n) for n in ("mm_tr", "mm_va", "mm_te"))
if _ms_tr is None:
    _ms_tr, _ms_va, _ms_te = (mm_split == s for s in ("train", "valid", "test"))

if MS_FILE_KEYS is None:
    _ms_file_keys = [k for k in (_g.get("BO_MODEL_KEY"), _g.get("MM_FOCUS"), _g.get("mm_best_budget")) if k]
else:
    _ms_file_keys = list(MS_FILE_KEYS)
_ms_file_keys = [tuple(k) for k in dict.fromkeys(tuple(k) for k in _ms_file_keys) if tuple(k) in mm_models]

_ms_conn = psycopg.connect(_ms_secret("SUPABASE_DB_URL"), connect_timeout=30, prepare_threshold=None,
                           application_name="mmm_colab_save_results")
with _ms_conn.cursor() as _c:
    _c.execute("select to_regclass('model.training_run') is not null")
    if not _c.fetchone()[0]:
        _ms_conn.close()
        raise RuntimeError("ยังไม่มี schema model: รัน sql/migrations/002_model_schema.sql ใน Supabase SQL Editor ก่อน")

_ms_metric_cols = ("MAPE_%", "WAPE_%", "RMSE_log", "bias_%")
_ms_roi_metric_cols = ("ROI_MAE", "ROI_x_true_median", "ROI_rank_corr", "total_ads_contrib_vs_true")
_MS_BAYES = _g.get("_MM_BAYES", {"bayes_hybrid_mmm", "bayes_hybrid_lift", "pymc_marketing_mmm", "pymc_marketing_lift"})
ms_run_ids = dict(_g.get("ms_run_ids", {}))

def _ms_save_run(cur, r):
    key = (r["model"], r["feature_set"])
    mdl = mm_models.get(key)
    feats = list(mm_feature_sets.get(key[1], [])) if key[1] in mm_feature_sets else []
    sel = [t for t, k in (("best_forecast", _g.get("mm_best_forecast")), ("best_budget", _g.get("mm_best_budget"))) if k and tuple(k) == key]
    sig_src = {"key": key, "build_id": _g.get("mm_build_id"),
               "vals": {c: _ms_f(r.get(c)) for c in r.index if c.startswith(("valid_", "test_")) or c in ("rhat_max", "fit_sec", "ROI_MAE")}}
    sig = _ms_md5(sig_src)
    cur.execute("""insert into model.training_run (run_signature, run_group, model_name, feature_set, n_features, features, build_id,
                       mart_table, train_weeks, valid_weeks, test_weeks, link, sampler_config, n_lift_tests, rhat_max, divergences,
                       ess_bulk_min, converged, budget_eligible, selected_as, fit_sec, lib_versions, notebook_url, notes)
                   values (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                   on conflict (run_signature) do nothing returning run_id""",
                (sig, _ms_group, key[0], key[1], _ms_f(r.get("n_features")), Jsonb(feats), _g.get("mm_build_id"),
                 _g.get("MM_MART_TABLE"), _ms_range(_ms_tr), _ms_range(_ms_va), _ms_range(_ms_te),
                 getattr(mdl, "link", None), Jsonb(_ms_json(_g.get("MM_PYMC"))) if key[0] in _MS_BAYES else None,
                 _ms_f(getattr(mdl, "n_lift", None)), _ms_f(r.get("rhat_max")),
                 None if _ms_f(r.get("divergences")) is None else int(r.get("divergences")), _ms_f(r.get("ess_bulk_min")),
                 _ms_b(r.get("converged")), _ms_b(r.get("budget_eligible")), sel or None, _ms_f(r.get("fit_sec")),
                 Jsonb(_ms_versions), MS_NOTEBOOK_URL, MS_NOTES or None))
    row = cur.fetchone()
    new = row is not None
    if not new:
        cur.execute("select run_id from model.training_run where run_signature = %s", (sig,))
        row = cur.fetchone()
    run_id = int(row[0])

    cur.execute("delete from model.metric where run_id = %s", (run_id,))
    mets = []
    for sp in ("valid", "test"):
        for m in _ms_metric_cols:
            if f"{sp}_{m}" in r.index and _ms_f(r[f"{sp}_{m}"]) is not None:
                mets.append((run_id, sp, m, _ms_f(r[f"{sp}_{m}"])))
        if f"beats_naive_{sp}" in r.index and _ms_b(r[f"beats_naive_{sp}"]) is not None:
            mets.append((run_id, sp, "beats_naive", float(bool(r[f"beats_naive_{sp}"]))))
    roi_win = r.get("roi_window") if isinstance(r.get("roi_window"), str) else "train"
    for m in _ms_roi_metric_cols:
        if m in r.index and _ms_f(r[m]) is not None:
            mets.append((run_id, roi_win, m, _ms_f(r[m])))
    if mets:
        cur.executemany("insert into model.metric (run_id, split, metric, value) values (%s, %s, %s, %s)", mets)

    cur.execute("delete from model.channel_roi where run_id = %s", (run_id,))
    rd = _g.get("mm_roi_df")
    if rd is not None and len(rd):
        rr = rd[(rd["model"] == key[0]) & (rd["feature_set"] == key[1])]
        cur.executemany("""insert into model.channel_roi (run_id, channel, roi_window, spend_thb, contribution_thb, model_roi,
                               roi_p05, roi_p95, true_roi, abs_err) values (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)""",
                        [(run_id, x["channel"], x.get("roi_window", roi_win), _ms_f(x.get("spend_thb")), _ms_f(x.get("contribution_thb")),
                          _ms_f(x.get("model_roi")), _ms_f(x.get("model_roi_p05")), _ms_f(x.get("model_roi_p95")),
                          _ms_f(x.get("true_roi")), _ms_f(x.get("abs_err"))) for _, x in rr.iterrows()])

    cur.execute("delete from model.weekly_prediction where run_id = %s", (run_id,))
    pdf = _g.get("mm_pred_df")
    col = f"{key[0]}|{key[1]}"
    if MS_SAVE_PREDICTIONS and pdf is not None and col in pdf.columns:
        pp = pdf[pdf["split"].isin(["valid", "test"]) & pdf[col].notna()]
        cur.executemany("insert into model.weekly_prediction (run_id, week_start, split, y_thb, pred_thb) values (%s, %s, %s, %s, %s)",
                        [(run_id, pd.Timestamp(w).date(), s, _ms_f(y), _ms_f(p))
                         for w, s, y, p in zip(pp["week_start"], pp["split"], pp["y_thb"], pp[col])])
    return run_id, new

print(f"บันทึกผลโมเดล {len(mm_leaderboard_df)} ตัว (run_group {_ms_group}) ...")
for _, _r in mm_leaderboard_df.iterrows():
    try:
        with _ms_conn.cursor() as _c:
            _rid, _new = _ms_save_run(_c, _r)
        _ms_conn.commit()
        ms_run_ids[(_r["model"], _r["feature_set"])] = _rid
        print(f"  {'ใหม่ ' if _new else 'มีแล้ว'} run_id {_rid:<5} {_r['model']:<22} {_r['feature_set']}")
    except Exception as e:
        _ms_conn.rollback()
        print(f"  บันทึกไม่ได้ {_r['model']} {_r['feature_set']}: {type(e).__name__}: {str(e)[:300]}")

def _ms_reduced_idata(mmm, thin=1):
    idata = mmm.idata
    det = {v.name for v in mmm.model.deterministics} if getattr(mmm, "model", None) is not None else set()
    red = idata.copy()
    is_tree = hasattr(red, "children")
    post = red["posterior"].to_dataset() if is_tree else red.posterior
    drop = [v for v in post.data_vars if v in det and "date" in post[v].dims]
    post = post.drop_vars(drop)
    if thin > 1:
        post = post.isel(draw=slice(None, None, thin))
    groups = list(red.children) if is_tree else list(red.groups())
    for g in ("posterior_predictive", "predictions", "prior", "prior_predictive", "log_likelihood"):
        if g in groups:
            if is_tree:
                del red[g]
            else:
                delattr(red, g)
    if is_tree:
        red["posterior"] = post
        if thin > 1 and "sample_stats" in red.children:
            red["sample_stats"] = red["sample_stats"].to_dataset().isel(draw=slice(None, None, thin))
    else:
        red.posterior = post
        if thin > 1 and "sample_stats" in red.groups():
            red.sample_stats = red.sample_stats.isel(draw=slice(None, None, thin))
    return red, drop, post

def _ms_write_model_file(mmm, path):
    orig = mmm.idata
    note = None
    for thin in (1, 2, 4, 8):
        red, drop, post = _ms_reduced_idata(mmm, thin)
        enc_key = "/posterior" if hasattr(red, "children") else "posterior"
        mmm.idata = red
        try:
            try:
                mmm.save(path, encoding={enc_key: {v: {"zlib": True, "complevel": 4} for v in post.data_vars}})
            except Exception:
                mmm.save(path)
        finally:
            mmm.idata = orig
        mb = os.path.getsize(path) / 2 ** 20
        note = (f"ตัด deterministic รายสัปดาห์ออก ({', '.join(drop)}) คำนวณกลับได้ด้วย sample_posterior_predictive"
                + (f" ; thin draw ทุก {thin} ตัว" if thin > 1 else ""))
        if mb <= MS_MAX_FILE_MB:
            return mb, note
        print(f"    ไฟล์ {mb:.1f} MB เกิน {MS_MAX_FILE_MB} MB -> ลอง thin draw x{thin * 2}")
    raise RuntimeError(f"ไฟล์โมเดลยังเกิน {MS_MAX_FILE_MB} MB แม้ thin แล้ว")

if MS_SAVE_MODEL_FILE and _ms_file_keys:
    _ms_url, _ms_h = _ms_storage_headers()
    os.makedirs(MS_LOCAL_DIR, exist_ok=True)
    for _k in _ms_file_keys:
        _mdl, _rid = mm_models[_k], ms_run_ids.get(_k)
        if _rid is None or getattr(_mdl, "mmm", None) is None:
            print(f"  ข้ามไฟล์ {_k}: ไม่ใช่โมเดล PyMC-Marketing หรือยังไม่ได้บันทึก run")
            continue
        with _ms_conn.cursor() as _c:
            _c.execute("select model_file_path from model.training_run where run_id = %s", (_rid,))
            if _c.fetchone()[0]:
                print(f"  ไฟล์โมเดลของ run_id {_rid} อยู่ใน Storage แล้ว")
                continue
        _path = f"{MS_LOCAL_DIR}/{_k[0]}_{_k[1]}_run{_rid}.nc"
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                _mb, _note = _ms_write_model_file(_mdl.mmm, _path)
            with open(_path, "rb") as f:
                _blob = f.read()
            _sha = hashlib.sha256(_blob).hexdigest()
            print(f"  เขียนไฟล์ {_path} ({_mb:.1f} MB)")
            if not _ms_url:
                print("  ไม่มี SUPABASE_URL / SUPABASE_SECRET_KEY -> เก็บไฟล์ไว้ใน /content เท่านั้น (หายเมื่อ runtime หลุด)")
                continue
            _obj = f"{_k[0]}/{_k[1]}/run_{_rid}_{_sha[:12]}.nc"
            _resp = requests.post(f"{_ms_url}/storage/v1/object/{MS_BUCKET}/{quote(_obj)}",
                                  headers=dict(_ms_h, **{"Content-Type": "application/x-netcdf", "x-upsert": "true"}),
                                  data=_blob, timeout=300)
            if _resp.status_code >= 300:
                print(f"  อัปโหลดไม่สำเร็จ HTTP {_resp.status_code}: {_resp.text[:300]}")
                continue
            with _ms_conn.cursor() as _c:
                _c.execute("""update model.training_run set model_file_bucket = %s, model_file_path = %s, model_file_bytes = %s,
                                  model_file_sha256 = %s, model_file_note = %s where run_id = %s""",
                           (MS_BUCKET, _obj, len(_blob), _sha, _note, _rid))
            _ms_conn.commit()
            print(f"  อัปโหลดแล้ว {MS_BUCKET}/{_obj}")
        except Exception as e:
            _ms_conn.rollback()
            print(f"  บันทึกไฟล์โมเดล {_k} ไม่ได้: {type(e).__name__}: {str(e)[:300]}")

ms_opt_id = _g.get("ms_opt_id")
if "bo_results_df" not in _g or _g.get("bo_champion") is None:
    print("\nยังไม่ได้รัน budget optimizer ใน runtime นี้ -> ข้ามส่วน optimizer (รัน cell นี้ซ้ำหลัง optimizer เสร็จ)")
else:
    _bk = tuple(_g.get("_bo_key") or _g.get("BO_MODEL_KEY") or ())
    _brid = ms_run_ids.get(_bk)
    _bch = list(_g.get("BO_CH", mm_chan))
    _fp = _g.get("bo_final_plan_df")
    _osig = _ms_md5({"run": _brid, "champion": bo_champion, "res": bo_results_df.round(6).to_csv(index=False),
                     "plan": None if _fp is None else _fp.round(6).to_csv(index=False)})
    _cfg = {k: _g[k] for k in ("BO_DRAWS", "BO_RISK_LAMBDA", "BO_CVAR_Q", "BO_BAG_DRAWS", "BO_GREEDY_STEPS", "BO_DE",
                               "BO_TAIL_WEEKS", "BO_TIE_TOL", "BO_SIMPLICITY_ORDER", "BO_BUDGET_THB") if k in _g}
    _bm = _g.get("BO_BOUNDS_MULT")
    _plan_b = int(_fp.loc[_fp["channel"] == "TOTAL", "budget_thb"].iloc[0]) if _fp is not None and (_fp["channel"] == "TOTAL").any() else None
    try:
        with _ms_conn.cursor() as _c:
            _c.execute("""insert into model.optimizer_run (opt_signature, run_id, champion, rule_metric, select_window, report_window,
                              plan_window, plan_budget_thb, bounds_mult, truth_check, config, notes)
                          values (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                          on conflict (opt_signature) do nothing returning opt_id""",
                       (_osig, _brid, bo_champion, _g.get("_bo_rule_col"), _g.get("BO_SELECT_WINDOW"), _g.get("BO_REPORT_WINDOW"),
                        _g.get("BO_PLAN_WINDOW"), _plan_b, [float(x) for x in _bm] if _bm else None,
                        Jsonb(_ms_json(_g.get("bo_truth_check", {}))), Jsonb(_ms_json(_cfg)), MS_NOTES or None))
            _row = _c.fetchone()
            _onew = _row is not None
            if not _onew:
                _c.execute("select opt_id from model.optimizer_run where opt_signature = %s", (_osig,))
                _row = _c.fetchone()
            ms_opt_id = int(_row[0])
            _c.execute("delete from model.optimizer_result where opt_id = %s", (ms_opt_id,))
            _c.execute("delete from model.budget_allocation where opt_id = %s", (ms_opt_id,))
            _sel_w = _g.get("BO_SELECT_WINDOW")
            _res, _alloc = [], []
            for _, x in bo_results_df.iterrows():
                _res.append((ms_opt_id, x["window"], x["method"], _ms_f(x.get("budget_thb")), _ms_f(x.get("model_rev_mean")),
                             _ms_f(x.get("model_rev_p10")), _ms_f(x.get("model_rev_p90")), _ms_f(x.get("model_lift_thb")),
                             _ms_f(x.get("model_lift_%")), _ms_f(x.get("model_prob_beats_current")), _ms_f(x.get("true_rev")),
                             _ms_f(x.get("true_lift_thb")), _ms_f(x.get("true_lift_%")), _ms_f(x.get("true_roi")),
                             _ms_f(x.get("pct_of_oracle_gain")), _ms_b(x.get("eligible")),
                             bool(x["method"] == bo_champion), _ms_f(x.get("sec"))))
                for ch in _bch:
                    sh = _ms_f(x.get(f"share_{ch}"))
                    if sh is not None:
                        _alloc.append((ms_opt_id, x["window"], x["method"], ch, sh * float(x["budget_thb"]), sh, None, None, None, None))
            if _fp is not None:
                for _, x in _fp[_fp["channel"] != "TOTAL"].iterrows():
                    _alloc.append((ms_opt_id, "final_plan", bo_champion, x["channel"], float(x["budget_thb"]), _ms_f(x.get("share_%")) / 100,
                                   _ms_f(x.get("current_thb")), _ms_f(x.get("change_%")), _ms_f(x.get("model_roi_at_plan")),
                                   _ms_f(x.get("true_roi_at_plan"))))
            _c.executemany("""insert into model.optimizer_result (opt_id, window_name, method, budget_thb, model_rev_mean, model_rev_p10,
                                  model_rev_p90, model_lift_thb, model_lift_pct, model_prob_beats_current, true_rev, true_lift_thb,
                                  true_lift_pct, true_roi, pct_of_oracle_gain, eligible, is_champion, sec)
                              values (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)""", _res)
            _c.executemany("""insert into model.budget_allocation (opt_id, window_name, method, channel, budget_thb, share, current_thb,
                                  change_pct, model_roi_at_plan, true_roi_at_plan) values (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)""", _alloc)
        _ms_conn.commit()
        print(f"\nบันทึกผล optimizer: opt_id {ms_opt_id} ({'ใหม่' if _onew else 'มีแล้ว เขียนทับรายละเอียด'}) | โมเดล {_bk} run_id {_brid} "
              f"| champion {bo_champion} | {len(_res)} แถวผลวิธี, {len(_alloc)} แถวงบต่อช่องทาง")
    except Exception as e:
        _ms_conn.rollback()
        print(f"\nบันทึกผล optimizer ไม่ได้: {type(e).__name__}: {str(e)[:300]}")

with _ms_conn.cursor() as _c:
    _c.execute("""select r.run_id, r.model_name, r.feature_set, r.rhat_max, r.selected_as, r.model_file_path,
                         max(m.value) filter (where m.split = 'valid' and m.metric = 'MAPE_%%') as valid_mape,
                         max(m.value) filter (where m.split = 'test' and m.metric = 'MAPE_%%') as test_mape
                  from model.training_run r left join model.metric m using (run_id)
                  where r.run_id = any(%s) group by r.run_id order by r.run_id""", (list(ms_run_ids.values()),))
    _cols = [d.name for d in _c.description]
    ms_saved_df = pd.DataFrame(_c.fetchall(), columns=_cols)
    _c.execute("select pg_size_pretty(pg_total_relation_size('model.training_run') + pg_total_relation_size('model.metric') "
               "+ pg_total_relation_size('model.channel_roi') + pg_total_relation_size('model.weekly_prediction') "
               "+ pg_total_relation_size('model.optimizer_result') + pg_total_relation_size('model.budget_allocation')), "
               "pg_size_pretty(pg_database_size(current_database()))")
    _sz = _c.fetchone()
_ms_conn.close()
try:
    display(ms_saved_df)
except NameError:
    print(ms_saved_df.to_string())
print(f"schema model ใช้พื้นที่ {_sz[0]} | ทั้งฐานข้อมูล {_sz[1]} (Free plan 500 MB) | {time.time() - _ms_t0:.0f} วินาที")
print("ตัวแปร: ms_run_ids (model, feature_set) -> run_id, ms_opt_id, ms_saved_df ; โหลดโมเดลกลับ: ms_load_model(run_id)")

def ms_load_model(run_id, local_dir=MS_LOCAL_DIR):
    from pymc_marketing.mmm import MMM
    with psycopg.connect(_ms_secret("SUPABASE_DB_URL"), connect_timeout=30, prepare_threshold=None) as conn, conn.cursor() as cur:
        cur.execute("select model_file_bucket, model_file_path, model_file_sha256 from model.training_run where run_id = %s", (run_id,))
        row = cur.fetchone()
    if not row or not row[1]:
        raise RuntimeError(f"run_id {run_id} ไม่มีไฟล์โมเดลใน Storage")
    path = f"{local_dir}/{os.path.basename(row[1])}"
    if not (os.path.exists(path) and hashlib.sha256(open(path, "rb").read()).hexdigest() == row[2]):
        url, h = _ms_storage_headers()
        if not url:
            raise RuntimeError("ต้องมี SUPABASE_URL + SUPABASE_SECRET_KEY ใน Colab Secrets")
        resp = requests.get(f"{url}/storage/v1/object/{row[0]}/{quote(row[1])}", headers=h, timeout=300)
        resp.raise_for_status()
        os.makedirs(local_dir, exist_ok=True)
        with open(path, "wb") as f:
            f.write(resp.content)
        if hashlib.sha256(resp.content).hexdigest() != row[2]:
            raise RuntimeError("sha256 ของไฟล์ที่ดาวน์โหลดไม่ตรงกับที่บันทึกไว้")
    return MMM.load(path)
