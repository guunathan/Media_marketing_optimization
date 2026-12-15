from __future__ import annotations

import logging
from dataclasses import dataclass, field

import pandas as pd

from mmo.features.clean import CleanOptions, CleanResult, clean, load_staging, load_true_roi
from mmo.features.dataset import FinalDataset, FinalOptions, build_dataset, final_feature_list
from mmo.features.mart import PublishOptions, publish
from mmo.features.selection import (
    RelationshipOptions,
    SelectionOptions,
    SelectionResult,
    feature_relationship,
    select_features,
)
from mmo.features.transform import TransformOptions, TransformResult, geometric_adstock, hill_saturation, transform

log = logging.getLogger("mmo.features")


@dataclass
class FeatureOptions:
    clean: CleanOptions = field(default_factory=CleanOptions)
    transform: TransformOptions = field(default_factory=TransformOptions)
    relationship: RelationshipOptions = field(default_factory=RelationshipOptions)
    selection: SelectionOptions = field(default_factory=SelectionOptions)
    final: FinalOptions = field(default_factory=FinalOptions)
    publish: PublishOptions = field(default_factory=PublishOptions)


@dataclass
class FeatureRun:
    cleaned: CleanResult
    transformed: TransformResult
    relationship: pd.DataFrame
    selection: SelectionResult
    dataset: FinalDataset
    build_id: int | None = None

    def mart_params(self, options: FinalOptions | None = None) -> dict:
        o = options or FinalOptions()
        s = self.selection
        return {
            "transform_params": self.transformed.params,
            "selection": {
                "media_params_lambda_half": {k: list(v) for k, v in s.media_params.items()},
                "ridge_alpha": s.alpha,
                "chosen_groups": s.chosen_groups,
                "added_groups": o.add_groups,
                "drop_groups": o.drop_groups,
                "flag_cols_kept": o.keep_flag_cols,
            },
        }


def build_features(
    meta: dict,
    staging: dict[str, pd.DataFrame],
    true_roi: dict[str, float] | None = None,
    options: FeatureOptions | None = None,
) -> FeatureRun:
    o = options or FeatureOptions()
    cleaned = clean(meta, staging, o.clean)
    transformed = transform(cleaned.weekly, cleaned.columns, staging, o.transform)
    rel = feature_relationship(transformed.model, staging, o.relationship)
    sel = select_features(transformed.model, cleaned.weekly, rel, true_roi, o.selection)
    final = final_feature_list(transformed.model, sel.selected_features, o.final)
    ds = build_dataset(transformed.model, final, transformed.log, o.final)
    log.info("features: %d selected, %d final", len(sel.selected_features), len(final.features))
    return FeatureRun(cleaned, transformed, rel, sel, ds)


def run(conn, options: FeatureOptions | None = None, publish_mart: bool = True) -> FeatureRun:
    o = options or FeatureOptions()
    meta, staging = load_staging(conn)
    try:
        true_roi = load_true_roi(conn)
    except Exception as e:
        conn.rollback()
        log.warning("true ROI not available from raw.experiment_results: %s", e)
        true_roi = None
    result = build_features(meta, staging, true_roi, o)
    if publish_mart:
        tgt = result.cleaned.target
        pub = PublishOptions(**{**o.publish.__dict__, "target_source": f"staging.{tgt[0]}.{tgt[1]}"})
        result.build_id = publish(conn, result.dataset, result.transformed.log, result.mart_params(o.final), pub)
    return result


__all__ = [
    "CleanOptions",
    "FeatureOptions",
    "FeatureRun",
    "FinalOptions",
    "PublishOptions",
    "RelationshipOptions",
    "SelectionOptions",
    "TransformOptions",
    "build_dataset",
    "build_features",
    "clean",
    "feature_relationship",
    "final_feature_list",
    "geometric_adstock",
    "hill_saturation",
    "load_staging",
    "publish",
    "run",
    "select_features",
    "transform",
]
