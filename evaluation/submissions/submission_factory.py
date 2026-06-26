#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from .argoverse1_submission import generate_argoverse1_submission


def generate_submission(
    checkpoint_path,
    dataset_name,
    data_path,
    split,
    output_path,
    batch_size=128,
    device="cpu",
    obs_len=None,
    pred_len=None,
):
    name = dataset_name.lower()

    if name in {"argoverse1", "argoverse_1", "av1"}:
        return generate_argoverse1_submission(
            checkpoint_path=checkpoint_path,
            dataset_name=dataset_name,
            data_path=data_path,
            split=split,
            output_path=output_path,
            batch_size=batch_size,
            device=device,
            obs_len=obs_len,
            pred_len=pred_len,
        )

    raise NotImplementedError(f"Submission mode is not implemented for dataset: {dataset_name}")
