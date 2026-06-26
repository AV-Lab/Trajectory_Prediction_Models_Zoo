#!/usr/bin/env python3
# -*- coding: utf-8 -*-


def ensure_scenarios_available(provider, dataset_name, split, obs_len=None, pred_len=None):
    if provider.scene_names:
        return

    dataset = getattr(provider, "dataset", None)
    message = _empty_dataset_message(
        dataset=dataset,
        dataset_name=dataset_name,
        split=split,
        obs_len=obs_len,
        pred_len=pred_len,
    )
    raise ValueError(message)


def _empty_dataset_message(dataset, dataset_name, split, obs_len=None, pred_len=None):
    lines = [
        f"No scenarios found for {dataset_name} / {split}.",
        "The GUI was not started.",
    ]

    split_info = getattr(dataset, "split_info", {}) or {}
    sequence_len = split_info.get("sequence_len")
    has_future = split_info.get("has_future")
    obs_len = _resolve_len(obs_len, getattr(dataset, "obs_len", None))
    pred_len = _resolve_len(pred_len, getattr(dataset, "pred_len", None))

    if sequence_len is not None and obs_len is not None:
        if has_future is False:
            lines.append(
                f"This split has {sequence_len} observed timestamps per scenario and no future ground truth."
            )
            lines.append(f"Requested obs_len={obs_len}; reduce obs_len if it is larger than {sequence_len}.")
        elif pred_len is not None:
            required = obs_len + pred_len
            lines.append(
                f"Requested obs_len={obs_len} and pred_len={pred_len}, requiring {required} timestamps."
            )
            lines.append(f"This split has {sequence_len} timestamps per scenario.")
            if required > sequence_len:
                lines.append("Reduce obs_len/pred_len or choose a split with longer scenarios.")
        else:
            lines.append(f"This split has {sequence_len} timestamps per scenario.")
    else:
        lines.append("Check the dataset path, split name, obs_len/pred_len, and scenario filters.")

    return "\n".join(lines)


def _resolve_len(value, fallback):
    if value is None:
        value = fallback
    if value is None:
        return None
    return int(value)
