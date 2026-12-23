"""DIPY 逐线段筛选解剖候选，再由 SCIL OracleFilterer 评分并导出。"""

import argparse
import json
import numpy as np
import pandas as pd
import nibabel as nib
from dipy.tracking.streamline import length
from dipy.tracking.utils import target_line_based
from common import cfg, paths, subject_input, digest, load_oracle, save_json
from track import signature

options = cfg["filter"]
regions = ["pons_L", "pons_R", "CC_mid", "CB", "MCP", "SCP"]


def select(lines, masks, right, mm):
    """点以个体体素中心为原点。DIPY 检查经过的每个体素，不能只看顶点。"""
    low, high = cfg["track"]["length_mm"]
    valid = (mm >= low) & (mm <= high)
    hit = np.zeros(len(lines), dtype="uint16")
    # 仅对长度达标的路径判断 ROI 相交。用同一个数组对象取回原始播种序号。
    idx = np.flatnonzero(valid)
    pool = [lines[i] for i in idx]
    lookup = {id(x): i for i, x in zip(idx, pool)}
    if pool:
        for bit, mask in enumerate(masks):
            selected = target_line_based(pool, np.eye(4), mask)
            hits = np.fromiter((lookup[id(x)] for x in selected), dtype=int)
            hit[hits] |= 1 << bit
        outside = [
            i for i in idx if np.any(lines[i] < -0.5) or np.any(lines[i] >= np.array(masks[0].shape) - 0.5)
        ]
        hit[outside] |= 1 << 15
    ipsi = (hit & np.where(right, 2, 1)) != 0
    return hit, valid, ipsi


def export(path, ref, lines, ids, labels, seed, scores=None, flags=None):
    """原始体素坐标经个体仿射转换成 RAS 毫米。保留种子、来源与路径编号。"""
    header = nib.streamlines.TrkFile.create_empty_header()
    header.update(
        dimensions=ref.shape,
        voxel_sizes=ref.header.get_zooms(),
        voxel_to_rasmm=ref.affine,
        voxel_order="".join(nib.aff2axcodes(ref.affine)),
    )

    def ras(x):
        return nib.affines.apply_affine(ref.affine, x).astype("f")

    tags = {}
    if len(ids):
        tags = dict(
            attempt_id=ids[:, None].astype("f"), HMAT=labels[ids, None].astype("f"), seed_RAS=ras(seed[ids])
        )
        if scores is not None:
            tags.update(oracle_score=scores[ids, None], stop_flag=flags[ids, None].astype("f"))
    tg = nib.streamlines.Tractogram(
        [ras(lines[i]) for i in ids], data_per_streamline=tags, affine_to_rasmm=np.eye(4)
    )
    nib.streamlines.save(nib.streamlines.TrkFile(tg, header=header), str(path))


def score(model, path, sid, n):
    """上游过滤器只返回计数。同步记录每批原始分数，再同返回计数核对。"""
    if n == 0:
        return np.empty(0, dtype="f")
    predict = model.model.predict
    blocks = []

    def capture(lines):
        block = predict(lines)
        blocks.append(block.copy())
        return block

    model.model.predict = capture
    try:
        passed, total = model(str(path), str(subject_input(sid) / "b0.nii.gz"))
    finally:
        model.model.predict = predict
    values = np.concatenate(blocks)
    assert len(values) == total == n and np.isfinite(values).all()
    assert int((values > 0.5).sum()) == passed
    return values


def visits(ref, lines, ids, half, path):
    """同一流线在一个体素只计一次。沿用固定两半播种计算覆盖图的 Dice。"""
    image = np.zeros(ref.shape, dtype="i")
    dice = ""
    if len(ids):
        selected = [lines[i] for i in ids]
        ijk = np.rint(np.concatenate(selected)).astype("i")
        rid = np.ravel_multi_index(ijk.T, ref.shape)
        key = rid + np.repeat(np.arange(len(ids), dtype=np.int64) * image.size, [len(x) for x in selected])
        which, cells = np.divmod(np.unique(key), image.size)
        np.add.at(image.ravel(), cells, 1)
        split = half[ids[which]]
        a, b = np.unique(cells[split]), np.unique(cells[~split])
        dice = round(2 * len(np.intersect1d(a, b)) / (len(a) + len(b)), 6)
    nii = nib.Nifti1Image(image, ref.affine)
    nii.set_qform(ref.affine, code=2)
    nii.set_sform(ref.affine, code=2)
    nib.save(nii, path)
    return dice


def run(sid):
    if not 0 <= options["keep_above"] <= 1:
        raise ValueError("离线评分阈值必须在 0 到 1 之间")
    folder = paths["work"] / sid
    anatomy = paths["anatomy"] / sid
    # 重算期间不改写已发布结果。完成一个被试后再逐文件原子替换。
    final = paths["results"] / sid
    out = paths["results"] / (".pending_" + sid)
    candidates = folder / "candidates"
    done = json.loads((folder / "completed.json").read_text())
    if done["settings"] != digest(folder / "tracking.json") or json.loads(
        (folder / "tracking.json").read_text()
    ) != signature(sid):
        raise ValueError("追踪输入与配置不一致，请先核查 track 阶段")
    if (
        not options["oracle_filtering"]
        or options["oracle_batch"] != 1024
        or options["include"] != "ipsilateral_pons"
    ):
        raise ValueError("筛选要求同侧脑桥通行及上游离线 Oracle")
    masks = [nib.load(anatomy / (key + ".nii.gz")) for key in regions]
    ref = nib.load(anatomy / "seeds.nii.gz")
    assert all(m.shape == ref.shape and np.allclose(m.affine, ref.affine) for m in masks)
    masks = [np.asarray(m.dataobj, dtype="uint8") for m in masks]
    assert done["seeds"] == digest(folder / "seeds.npz")
    with np.load(folder / "seeds.npz") as z:
        seed, lab = z["ijk"], z["labels"]
    n = len(seed)
    names = cfg["labels"]
    right = np.array([False] + [x.startswith("R_") for x in names])[lab]
    lines = {}
    hits = np.zeros(n, "uint16")
    mm = np.empty(n)
    flags = np.empty(n, "uint8")
    online = np.empty(n, "f")
    calls = np.empty(n, "i2")
    valid, ipsi = np.zeros(n, bool), np.zeros(n, bool)
    count = 0
    for j, (name, expected) in enumerate(sorted(done["batches"].items()), 1):
        file = folder / "tracking" / name
        if digest(file) != expected:
            raise ValueError(f"批次校验失败 {name}")
        with np.load(file) as z:
            sizes = z["sizes"]
            assert int(z["left"]) == count
            block = slice(count, count + len(sizes))
            flags[block], online[block], calls[block] = z["flags"], z["online_score"], z["checks"]
            paths_in_batch = np.split(z["xyz"], np.cumsum(sizes)[:-1])
        mm[block] = np.atleast_1d(length(paths_in_batch)) * float(ref.header.get_zooms()[0])
        hits[block], valid[block], ipsi[block] = select(paths_in_batch, masks, right[block], mm[block])
        for i in np.flatnonzero(ipsi[block]):
            lines[count + i] = paths_in_batch[i].copy()
        count += len(sizes)
        if j % 10 == 0:
            print(sid, "DIPY 已检查", j, "/", len(done["batches"]), flush=True)
    assert count == n == done["attempts"] and np.array_equal((flags & 64) > 0, online < 0.5)
    gate = valid & ipsi
    keep = gate.copy()
    rules = {key: (hits & (1 << regions.index(key))) != 0 for key in regions[2:]}
    rules["contralateral_pons"] = (hits & np.where(right, 1, 2)) != 0
    rules["outside_grid"] = (hits & 32768) != 0
    exclusions = []
    for rule in options["exclude"]:
        loss = keep & rules[rule]
        for k, key in enumerate(names, 1):
            match = (lab == k) & gate
            exclusions.append(
                dict(
                    subject=sid,
                    side=key[0],
                    origin=key[2:],
                    rule=rule,
                    pre_exclusion=match.sum(),
                    any_hit=(rules[rule] & match).sum(),
                    removed_sequentially=(loss & match).sum(),
                )
            )
        keep &= ~loss
    model = load_oracle()
    from tractoracle_irt.filterers.oracle.oracle_filterer import OracleFilterer as oracle_filterer

    scorer = oracle_filterer(str(paths["models"] / cfg["track"]["oracle"]), model.device)
    candidates.mkdir(exist_ok=True, parents=True)
    out.mkdir(exist_ok=True, parents=True)
    offline = np.full(n, np.nan, "f")
    for k, key in enumerate(names, 1):
        ids = np.flatnonzero(keep & (lab == k))
        file = candidates / (key + ".trk")
        export(file, ref, lines, ids, lab, seed)
        offline[ids] = score(scorer, file, sid, len(ids))
    assert np.array_equal(np.isfinite(offline), keep)
    selected = offline > options["keep_above"]
    # 播种体素内部按固定序号等分，不按是否被保留分半。
    vox = np.ravel_multi_index(np.rint(seed).astype(int).T, ref.shape)
    reps = cfg["track"]["seeds_per_voxel"]
    order = np.argsort(vox, kind="stable").reshape(-1, reps)
    assert reps % 2 == 0 and np.all(np.ptp(vox[order], axis=1) == 0)
    first = np.zeros(n, bool)
    first[order[:, : reps // 2]] = True
    stopped = (flags & 64) > 0
    rows = []
    for k, key in enumerate(names, 1):
        same = lab == k
        ids = np.flatnonzero(selected & same)
        export(out / (key + ".trk"), ref, lines, ids, lab, seed, offline, flags)
        dice = visits(ref, lines, ids, first, out / (key + "_visits.nii.gz"))
        nv = len(np.unique(vox[same]))
        nc = len(np.unique(vox[ids]))
        row = dict(subject=sid, side=key[0], origin=key[2:], hmat=k, seed_voxels=nv, seeds=int(same.sum()))
        stats = dict(
            length_pass=valid,
            ipsi_pons=gate,
            excluded=gate & ~keep,
            online_checked=calls > 0,
            online_stops=stopped,
            online_only=flags == 64,
            anatomy_kept=keep,
            anatomy_with_online_stop=keep & stopped,
            anatomy_without_check=keep & (calls == 0),
            offline_rejected=keep & ~selected,
            offline_at_boundary=offline == options["keep_above"],
            kept=selected,
            kept_with_online_stop=selected & stopped,
            kept_without_check=selected & (calls == 0),
        )
        row.update({field: int((mask & same).sum()) for field, mask in stats.items()})
        row.update(
            per_1000=round(1000 * len(ids) / row["seeds"], 5),
            reached_voxels=nc,
            seed_voxel_coverage=round(nc / nv, 6),
            median_length_mm=round(float(np.median(mm[ids])), 3) if len(ids) else "",
            half1=int(first[ids].sum()),
            half2=int((~first[ids]).sum()),
            split_dice=dice,
        )
        rows.append(row)
    ix = np.flatnonzero(keep)
    ratings = pd.DataFrame(
        dict(
            subject=sid,
            attempt_id=ix,
            source=np.array(names)[lab[ix] - 1],
            length_mm=mm[ix].round(4),
            stop_flag=flags[ix],
            online_checks=calls[ix],
            last_online_score=online[ix].astype(float),
            offline_score=offline[ix].astype(float),
            passed=selected[ix].astype(int),
        )
    )
    for name, table in [
        ("oracle_scores", ratings),
        ("exclusions", pd.DataFrame(exclusions)),
        ("counts", pd.DataFrame(rows)),
    ]:
        table.to_csv(out / (name + ".tsv"), index=False, sep="\t")
    np.savez_compressed(
        out / "audit.npz",
        attempt_id=np.flatnonzero(selected).astype("i"),
        hit_bits=hits,
        length_mm=mm,
        stop_flag=flags,
        anatomy_kept=keep,
        oracle_score=offline,
        online_score=online,
        online_checks=calls,
        hmat=lab,
        seed_ijk=seed,
        hit_ipsilateral=ipsi,
        length_pass=valid,
        kept=selected,
        half1=first,
    )
    save_json(
        out / "checks.json",
        dict(
            subject=sid,
            settings=options,
            tracking=digest(folder / "completed.json"),
            attempts=n,
            anatomy_kept=int(keep.sum()),
            kept=int(selected.sum()),
            oracle_stops=int(stopped.sum()),
        ),
    )
    final.mkdir(exist_ok=True, parents=True)
    for source in sorted(out.iterdir(), key=lambda p: p.name == "checks.json"):
        if (
            source.is_file()
            and not source.is_symlink()
            and source.suffix in (".tsv", ".trk", ".gz", ".npz", ".json")
        ):
            source.replace(final / source.name)
    out.rmdir()
    print(sid, "通过解剖", keep.sum(), "离线通过", selected.sum(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("subject", choices=cfg["subjects"])
    run(parser.parse_args().subject)
