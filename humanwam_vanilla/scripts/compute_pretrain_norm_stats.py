#!/usr/bin/env python3
"""Compute train-window state/action z-score per dataset and native robot."""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from humanwam.pretrain_data import (
    Source,
    manifest_roots,
    read_json,
    resolve_control_contract,
    resolve_source_mapping,
    stats_path,
    write_json,
)


class Moments:
    def __init__(self):
        self.count = self.mean = self.m2 = None

    def add(self, values, valid):
        values = values.reshape(-1, values.shape[-1]).astype(np.float64)
        valid = valid.reshape(values.shape)
        count = valid.sum(axis=0)
        mean = np.where(valid, values, 0).sum(axis=0) / np.maximum(count, 1)
        m2 = np.square(np.where(valid, values - mean, 0)).sum(axis=0)
        self.merge(count, mean, m2)

    def merge(self, count, mean, m2):
        if self.count is None:
            self.count, self.mean, self.m2 = count, mean, m2
            return
        if self.count.shape != count.shape:
            raise ValueError(
                "Different control dimensions within one normalization group"
            )
        total = self.count + count
        delta = mean - self.mean
        self.m2 += m2 + delta**2 * self.count * count / np.maximum(total, 1)
        self.mean += delta * count / np.maximum(total, 1)
        self.count = total

    def result(self):
        if self.count is None:
            raise ValueError("No training windows")
        std = np.sqrt(np.maximum(self.m2, 0) / np.maximum(self.count, 1))
        # Identity scale for absent/constant dimensions; count preserves coverage.
        std[std == 0] = 1
        return {
            f"global_{key}": values.tolist()
            for key, values in (
                ("count", self.count),
                ("mean", self.mean),
                ("std", std),
            )
        }


def calculate(item):
    root, entry, window, stride = item
    source = Source(root, entry, window)
    state, action = Moments(), Moments()
    steps = 0
    for s, sm, a, am in source.control_batches(stride=stride):
        state.add(s, sm)
        action.add(a, am)
        steps += len(s)
    return source.contract, steps, state, action


def calculated_roots(args, pool, progress):
    if pool is None:
        for item in args:
            result = calculate(item)
            progress.update()
            yield result
        return

    pending = {pool.submit(calculate, item): i for i, item in enumerate(args)}
    ready = {}
    next_index = 0
    for future in as_completed(pending):
        ready[pending.pop(future)] = future.result()
        progress.update()
        # Report completions immediately, but merge in manifest order so
        # floating-point reductions are reproducible across worker counts.
        while next_index in ready:
            yield ready.pop(next_index)
            next_index += 1


def contract_differences(expected, actual, prefix=""):
    for key in sorted(expected.keys() | actual.keys()):
        left, right = expected.get(key, "<unset>"), actual.get(key, "<unset>")
        path = f"{prefix}{key}"
        if isinstance(left, dict) and isinstance(right, dict):
            yield from contract_differences(left, right, f"{path}.")
        elif left != right:
            yield f"  {path}: {left!r} vs {right!r}"


def check_group_contract(group, reference, root, contract):
    sample_root, expected = reference
    if expected != contract:
        details = "\n".join(contract_differences(expected, contract))
        raise ValueError(
            f"Inconsistent controller/window contract in {group}\n"
            f"  Reference: {sample_root}\n  Current:   {root}\n{details}\n"
            "Use separate source IDs for different action or window definitions."
        )


def run(jobs, grouped, contracts, output, workers, stride, overwrite):
    totals = {}
    parallelism = min(workers, len(jobs))
    pool = ProcessPoolExecutor(max_workers=parallelism) if parallelism > 1 else None
    try:
        args = [(*job, stride) for job in jobs]
        with tqdm(
            total=len(args),
            desc="Computing normalization",
            unit="root",
            dynamic_ncols=True,
        ) as progress:
            results = calculated_roots(args, pool, progress)
            for (root, _, _), group, (contract, count, state, action) in zip(
                jobs, grouped, results, strict=True
            ):
                check_group_contract(group, contracts[group], root, contract)
                if group not in totals:
                    totals[group] = ([0], Moments(), Moments())
                seen, ss, aa = totals[group]
                if count:
                    ss.merge(state.count, state.mean, state.m2)
                    aa.merge(action.count, action.mean, action.m2)
                seen[0] += count
    finally:
        if pool:
            pool.shutdown(cancel_futures=True)
    for group, (steps, state, action) in totals.items():
        if not steps[0]:
            raise ValueError(f"No training windows for {group}")
        path = stats_path(output, group)
        payload = {
            "state": {"default": state.result()},
            "action": {"default": action.result()},
            "pretrain_data": {
                "group": list(group),
                "contract": contracts[group][1],
                "split": "train",
                "windows": steps[0],
                "anchor_stride": stride,
            },
        }
        write_json(path, payload, overwrite=overwrite)
        print(f"{group[0]} / {group[1]}: {steps[0]} train windows -> {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument(
        "--show-mapping",
        action="store_true",
        help="Print resolved source mappings from metadata and exit",
    )
    parser.add_argument(
        "--dataset", action="append", help="Limit to a manifest source ID; repeatable"
    )
    parser.add_argument(
        "--robot-type", action="append", help="Limit to one or more robot types"
    )
    parser.add_argument("--workers", type=int, default=1, help="Parallel dataset roots")
    parser.add_argument(
        "--anchor-stride",
        type=int,
        default=1,
        help="Subsample anchors for a quick estimate",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.output is None and not args.show_mapping:
        parser.error("Provide an output directory when computing statistics")
    if min(args.workers, args.anchor_stride) < 1:
        parser.error("Positive worker count and anchor stride required")
    jobs, groups, mappings, contracts = [], [], {}, {}
    for root, entry, window in manifest_roots(
        args.manifest, set(args.dataset) if args.dataset else None
    ):
        info = read_json(root / "meta/info.json")
        robot = entry.get("robot_type") or info["robot_type"]
        if args.robot_type and robot not in args.robot_type:
            continue
        group = (entry["id"], robot)
        mapping = resolve_source_mapping(info, entry)
        jobs.append((root, entry, window))
        groups.append(group)
        if args.show_mapping:
            fields = dict(mapping["fields"])
            for category in ("state", "action"):
                if category in fields:
                    fields[category] = [
                        {
                            **part,
                            "width": part.get("width")
                            or int(np.prod(info["features"][part["key"]]["shape"])),
                        }
                        for part in fields[category]
                    ]
            resolved = {
                "dataset_id": entry["id"],
                "fps": info["fps"],
                **mapping,
                "fields": fields,
            }
            signature = json.dumps(resolved, sort_keys=True)
            item = mappings.setdefault(
                signature, {**resolved, "example_root": str(root), "root_count": 0}
            )
            item["root_count"] += 1
        else:
            contract = resolve_control_contract(root, info, mapping, window)
            check_group_contract(
                group, contracts.setdefault(group, (root, contract)), root, contract
            )
    if not jobs:
        parser.error("No selected roots")
    if args.show_mapping:
        print(json.dumps(list(mappings.values()), indent=2, ensure_ascii=False))
        return
    if not args.overwrite:
        for group in dict.fromkeys(groups):
            if stats_path(args.output, group).exists():
                parser.error(f"Statistics already exist for {group}; use --overwrite")
    run(
        jobs,
        groups,
        contracts,
        args.output,
        args.workers,
        args.anchor_stride,
        args.overwrite,
    )


if __name__ == "__main__":
    main()
