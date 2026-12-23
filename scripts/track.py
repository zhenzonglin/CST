"""从个体灰白交界播种，调用公开 SAC-IRT HCP 策略和在线 Oracle。"""

import argparse
import json
import nibabel as nib
import numpy as np
from common import cfg, paths, subject_input, digest, save_json, load_oracle

options = cfg["track"]


def seeds(sid, region):
    """固定抖动坐标和批次顺序，便于逐条复核及断点续算。"""
    rng = np.random.default_rng([options["random_seed"], int(sid)])
    ijk = np.repeat(np.argwhere(region > 0), options["seeds_per_voxel"], axis=0)
    rng.shuffle(ijk)
    xyz = (ijk + rng.random(ijk.shape) - 0.5).astype("f")
    xyz = np.clip(xyz, ijk - 0.49998, ijk + 0.49998).astype("f")
    return xyz, region[tuple(ijk.T)].astype("uint8")


def signature(sid):
    sources = [
        subject_input(sid) / "csd.nii.gz",
        paths["anatomy"] / sid / "seeds.nii.gz",
        paths["anatomy"] / sid / "wm.nii.gz",
    ]
    return dict(
        subject=sid,
        track=options,
        network=cfg["network"],
        labels=cfg["labels"],
        inputs={p.name: digest(p) for p in sources},
    )


def import_policy():
    """环境验收与正式追踪共用相同的导入及兼容处理。"""
    # scilpy 在新版本重命名了训练评估模块引用的函数。推理不调用此奖励函数。
    import sys

    # NumPy 2 把 scilpy 引用的索引辅助函数移入新模块。
    if np.lib.NumpyVersion(np.__version__) >= "2.0.0":
        from numpy.lib import _index_tricks_impl as index_tricks

        sys.modules.setdefault("numpy.lib.index_tricks", index_tricks)
    import scilpy.segment.streamlines as segment

    if not hasattr(segment, "filter_grid_roi_both"):
        segment.filter_grid_roi_both = segment.filter_grid_roi_both_ends
    from tractoracle_irt.datasets.utils import MRIDataVolume as volume
    from tractoracle_irt.environments.noisy_tracking_env import NoisyTrackingEnvironment as tracking_env
    from tractoracle_irt.algorithms.shared.offpolicy import SACActorCritic as policy
    from tractoracle_irt.algorithms.rl import RLAlgorithm as algorithm
    from tractoracle_irt.environments.stopping_criteria import StoppingFlags as flags
    return volume, tracking_env, policy, algorithm, flags


def build(sid, region):
    """原生体素坐标输入。权重、动作分布、步进和停止判断均调用上游实现。"""
    import torch

    oracle = load_oracle()
    volume, tracking_env, policy, algorithm, flags = import_policy()

    ref = nib.load(subject_input(sid) / "csd.nii.gz")
    mask = nib.load(paths["anatomy"] / sid / "wm.nii.gz")
    signal = np.ascontiguousarray(ref.get_fdata(dtype=np.float32))
    if (
        signal.shape != region.shape + (45,)
        or not np.isfinite(signal).all()
        or not np.allclose(mask.affine, ref.affine)
    ):
        raise ValueError("需要与个体掩膜同空间的八阶 45 通道 CSD")
    if not np.allclose(ref.header.get_zooms()[:3], options["voxel_mm"]) or nib.aff2axcodes(ref.affine) != (
        "L",
        "A",
        "S",
    ):
        raise ValueError("请检查输入分辨率与方向")
    agent_path = paths["models"] / options["agent"]
    if digest(agent_path) != options["agent_sha256"]:
        raise ValueError("策略权重校验失败")
    state = torch.load(agent_path, map_location="cpu", weights_only=True)["agent"]
    low, high = options["length_mm"]
    params = dict(
        cfg["network"],
        device=oracle.device,
        rng=np.random.RandomState(options["random_seed"]),
        npv=1,
        step_size=options["step_mm"],
        theta=options["angle_deg"],
        fa_map=None,
        noise=options["noise"],
        binary_stopping_threshold=options["wm_threshold"],
        min_length=low,
        max_length=high,
        target_sh_order=options["sh_order"],
        oracle_stopping_criterion=options["oracle_stopping"],
        oracle_crit_checkpoint=str(paths["models"] / options["oracle"]),
        oracle_reward_checkpoint=None,
        compute_reward=False,
        reward_with_gt=False,
        oracle_bonus=0,
        alignment_weighting=0,
        scoring_data=None,
        extractor_target=None,
    )
    data = (
        volume(signal, ref.affine),
        volume(np.asarray(mask.dataobj, dtype="uint8"), ref.affine),
        volume((region > 0).astype("uint8"), ref.affine),
        None,
        ref,
        None,
        None,
        None,
        None,
    )
    env = tracking_env(data, "testing", params)
    crit = env.stopping_criteria[flags.STOPPING_ORACLE]
    if crit.model is not oracle or crit.min_nb_steps != 5 * int(low / options["step_mm"]):
        raise ValueError("核查在线 Oracle 起始条件")
    agent = policy(env.get_state_size(), 3, params["hidden_dims"], oracle.device)
    agent.load_checkpoint(state)
    agent.eval()
    algo = algorithm(0, device=oracle.device)
    algo.agent = agent
    return env, algo, oracle, crit.min_nb_steps


def batch(engine, xyz, left, right):
    """记录最后一次在线评分。白质或转角停止时上游会移除末点。"""
    import torch

    env, algo, oracle, minimum = engine
    scores = np.full(right - left, np.nan, dtype="f")
    checks = np.zeros(right - left, dtype=np.int16)
    predict = oracle.predict

    def record(lines):
        values = predict(lines)
        scores[env.continue_idx] = values
        checks[env.continue_idx] += 1
        return values

    # 使用同一份预生成的种子，覆盖环境初始化时的临时种子。
    env.seeds = xyz
    torch.manual_seed(options["random_seed"] + left)
    oracle.predict = record
    try:
        state, _ = env.reset(left, right)
        algo.validation_episode(
            state, env, prob=options["probability"], enable_pbar=False, compute_reward=False
        )
        lines = env.get_streamlines().streamlines
    finally:
        oracle.predict = predict
    sizes = np.asarray(lines._lengths, dtype="i")
    flags = env.flags.astype("uint8")
    assert np.isfinite(lines._data).all() and np.array_equal(lines._data[lines._offsets], xyz[left:right])
    assert np.array_equal(np.maximum(sizes + ((flags & 5) != 0) - minimum, 0), checks)
    assert np.array_equal(scores < options["stopping_below"], (flags & 64) != 0)
    assert np.array_equal(np.isfinite(scores), checks > 0)
    return dict(xyz=lines._data, sizes=sizes, flags=flags, left=left, online_score=scores, checks=checks)


def track(sid):
    if not options["oracle_stopping"] or options["stopping_below"] != 0.5 or options["sh_order"] != 8:
        raise ValueError("本项目要求开启上游在线停止并使用八阶 HCP 权重")
    folder = paths["work"] / sid
    dest = folder / "tracking"
    dest.mkdir(parents=True, exist_ok=True)
    meta = folder / "tracking.json"
    sidecar = subject_input(sid) / "csd.json"
    meta_csd = json.loads(sidecar.read_text())
    if (
        options["sh_basis"] != "descoteaux07"
        or meta_csd.get("SphericalHarmonicBasis", "").upper() != "DESCOTEAUX"
        or meta_csd.get("SphericalHarmonicDegree") not in (8, None)
    ):
        raise ValueError("请检查八阶 Descoteaux 球谐系数及元数据")
    if options["seeds_per_voxel"] <= 0 or options["seeds_per_voxel"] % 2:
        raise ValueError("分半质控要求每个体素的播种次数为正偶数")
    record = signature(sid)
    if meta.exists():
        if json.loads(meta.read_text()) != record:
            raise ValueError("追踪配置或输入已变化，请切换 work 和 results 目录后重算")
    elif any(dest.glob("batch_*.npz")):
        raise ValueError("已有批次缺少来源记录，拒绝混用")
    else:
        save_json(meta, record)
    region = np.asarray(nib.load(paths["anatomy"] / sid / "seeds.nii.gz").dataobj)
    xyz, labels = seeds(sid, region)
    path = folder / "seeds.npz"
    if path.exists():
        with np.load(path) as old:
            assert np.array_equal(old["ijk"], xyz) and np.array_equal(old["labels"], labels)
    else:
        tmp = folder / ".seeds.npz"
        np.savez(tmp, ijk=xyz, labels=labels)
        tmp.replace(path)
    engine = None
    size = options["batch_size"]
    done = folder / "completed.json"
    cached = json.loads(done.read_text())["batches"] if done.exists() else {}
    hashes = {}
    for left in range(0, len(xyz), size):
        f = dest / f"batch_{left:07d}.npz"
        right = min(len(xyz), left + size)
        if not f.exists():
            if engine is None:
                engine = build(sid, region)
            tmp = dest / ("." + f.name)
            np.savez(tmp, **batch(engine, xyz, left, right))
            tmp.replace(f)
            print(sid, "已追踪", right, "/", len(xyz), flush=True)
        hashes[f.name] = digest(f)
        if f.name in cached and hashes[f.name] != cached[f.name]:
            raise ValueError(f"缓存批次校验失败 {f.name}")
        if not cached:
            with np.load(f) as z:
                assert int(z["left"]) == left and len(z["flags"]) == right - left
    save_json(done, dict(attempts=len(xyz), batches=hashes, seeds=digest(path), settings=digest(meta)))
    print(sid, "追踪就绪", len(xyz), "次", len(hashes), "批")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("subject", choices=cfg["subjects"])
    track(parser.parse_args().subject)
