"""在 HCP-YA 个体扩散网格上准备解剖、六来源播种和通行与排除掩膜。"""

import argparse
import gzip
import json
import os
import subprocess

import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to
from scipy import ndimage

from common import cfg, paths, subject_input, fsl_paths, manifest, ready


def prepare(sid):
    options = cfg["prepare"]
    resample = options["resampling"]
    registration = options["registration"]
    fsl = options["fsl"]
    interface = options["interface"]
    regions = options["regions"]
    reuse = options["reuse"]
    src = subject_input(sid)
    # 逐人开始前读到 gzip 末尾校验 CRC，防止把损坏的下载交给 FAST 或 GPU。
    if sid in manifest:
        if not ready(sid):
            raise ValueError(f"{sid} 下载未完成或大小不匹配")
        for filename in manifest[sid]:
            if filename.endswith(".json"):
                json.loads((src / filename).read_text())
            else:
                with gzip.open(src / filename, "rb") as stream:
                    while stream.read(4 * 1024 * 1024):
                        pass
        if not ready(sid):
            raise ValueError(f"{sid} 校验期间下载状态发生变化")
    dst = paths["anatomy"] / sid
    dst.mkdir(parents=True, exist_ok=True)
    ref = nib.load(src / "b0.nii.gz")

    def load(path):
        image = nib.load(path)
        if image.shape != ref.shape or not np.allclose(image.affine, ref.affine, atol=1e-4):
            raise ValueError(f"{sid} 与 b0 网格不符：{path}")
        return np.asarray(image.dataobj)

    def store(name, data, dtype=np.uint8):
        # 先写入暂存文件，避免中断后复用不完整的掩膜。
        output = dst / (name + ".nii.gz")
        if reuse and output.exists():
            if not np.array_equal(load(output), data):
                raise ValueError(f"{sid} 已有掩膜与当前计算不一致：{name}。请核对输入和配置。")
            return
        image = nib.Nifti1Image(np.asarray(data, dtype=dtype), ref.affine)
        image.set_qform(ref.affine, code=2)
        image.set_sform(ref.affine, code=2)
        temp = dst / ("." + output.name)
        nib.save(image, temp)
        temp.replace(output)

    # 同一 HCP 个体的 T1 和 b0 共享 AC-PC 物理空间；不做额外刚性配准。
    t1 = nib.load(src / "t1.nii.gz")
    if not (
        np.allclose(ref.header.get_zooms(), resample["dwi_spacing_mm"])
        and np.allclose(t1.header.get_zooms(), resample["t1_spacing_mm"])
        and np.allclose(t1.affine[:, 3], ref.affine[:, 3])
        and nib.aff2axcodes(t1.affine) == nib.aff2axcodes(ref.affine) == tuple("LAS")
    ):
        raise ValueError(f"{sid} 不满足预期的 HCP-YA 体素间距、原点或方向")
    brain = load(src / "brain_mask.nii.gz") > resample["mask_threshold"]
    fixed_path = dst / "t1_brain.nii.gz"
    if not reuse or not (fixed_path.exists() and (dst / "t1_dwi.nii.gz").exists()):
        t1_data = resample_from_to(t1, ref, order=resample["order"]).get_fdata(dtype=np.float32)
        store("t1_dwi", t1_data, np.float32)
        store("t1_brain", t1_data * brain, np.float32)

    # FSL FAST 组织标记。核对组织分割和部分容积图。
    fsl_dir, fast = fsl_paths()
    tissue = ["tissue_seg", "tissue_pve_1", "tissue_pve_2"]
    if not reuse or not all((dst / (name + ".nii.gz")).exists() for name in tissue):
        command = [
            str(fast),
            *map(str, fsl["fast_args"]),
            "-o",
            str(dst / "tissue"),
            str(fixed_path),
        ]
        subprocess.run(
            command, check=True, env={**os.environ, "FSLDIR": str(fsl_dir), "FSLOUTPUTTYPE": "NIFTI_GZ"}
        )
    seg = load(dst / "tissue_seg.nii.gz")

    # 完整个体直接复用配准和映射出的图谱，无需加载 ANTs。
    maps = ["HMAT", "JHU", "HO", "CBprob50", "CC_mid", "pons_L", "pons_R"]
    transforms = [dst / "mni2dwi_1Warp.nii.gz", dst / "mni2dwi_0GenericAffine.mat"]
    if not reuse or not all((dst / (key + ".nii.gz")).exists() for key in maps):
        os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = str(registration["threads"])
        import ants

        fixed = ants.image_read(str(fixed_path))
        template_path = fsl_dir / "data" / fsl["template"]
        if not reuse or not all(f.is_file() for f in transforms):
            result = ants.registration(
                fixed,
                ants.image_read(str(template_path)),
                type_of_transform=registration["transform"],
                outprefix=str(dst / "mni2dwi_"),
                aff_iterations=tuple(registration["affine_iterations"]),
                reg_iterations=tuple(registration["iterations"]),
                aff_random_sampling_rate=registration["sampling_rate"],
                syn_metric=registration["metric"],
                syn_sampling=registration["bins"],
                random_seed=registration["seed"],
                singleprecision=True,
                verbose=False,
            )
            ants.image_write(result["warpedmovout"], str(dst / "mni_t1_in_dwi.nii.gz"))

        def transfer(name, moving):
            image = ants.apply_transforms(
                fixed=fixed,
                moving=moving,
                transformlist=list(map(str, transforms)),
                interpolator="nearestNeighbor",
            )
            store(name, np.rint(image.numpy()).astype(np.uint8))

        transfer("HMAT", ants.image_read(str(paths["atlas"] / interface["hmat"])))
        for key, output in (("jhu", "JHU"), ("ho", "HO"), ("cerebellum", "CBprob50")):
            path = fsl_dir / "data" / fsl[key]
            atlas = ants.image_read(str(path))
            transfer(output, atlas)
            if key == "jhu":
                # 先在标准空间截取胼胝体正中区，再变换到个体空间。
                affine = nib.load(path).affine
                x = affine[0, 0] * np.arange(atlas.shape[0])[:, None, None] + affine[0, 3]
                center = np.isin(atlas.numpy(), regions["callosum"]) & (
                    np.abs(x) <= regions["midline_half_width_mm"]
                )
                transfer("CC_mid", atlas.new_image_like(center.astype("float32")))
        template = nib.load(template_path)
        for side in "LR":
            path = paths["atlas"] / regions["pons"].format(side=side)
            mask = nib.load(path)
            xyz = nib.affines.apply_affine(mask.affine, np.argwhere(np.asarray(mask.dataobj) > 0))
            if not (
                mask.shape == template.shape
                and np.allclose(mask.affine, template.affine)
                and np.allclose([xyz[:, 2].min(), xyz[:, 2].max()], regions["pons_mni_z_mm"])
                and (xyz[:, 0].mean() > 0) == (side == "R")
            ):
                raise ValueError(f"标准空间脑桥 ROI 的网格、层面或半球异常：{path}")
            transfer("pons_" + side, ants.image_read(str(path)))

    # HMAT 与灰白质六邻域交界相交；白质追踪范围包含独立定义的脑干非脑脊液组织。
    hmat, jhu, ho, cerebellum, middle, left, right = [load(dst / (key + ".nii.gz")) for key in maps]
    stem = ho == interface["brainstem"]
    cb = cerebellum > 0
    wm = ((seg == interface["white"]) | (stem & (seg >= interface["gray"]))) & brain
    gm = (seg == interface["gray"]) & ~stem & ~cb & brain & ~np.isin(ho, interface["exclude_deep"])
    gray_edge = gm & ndimage.binary_dilation(wm)
    white_edge = wm & ndimage.binary_dilation(gm)
    seeds = hmat * ((gray_edge | white_edge) & ~cb & ~stem)
    mcp = np.isin(jhu, regions["mcp"]) & ~stem
    scp = np.isin(jhu, regions["scp"])
    if set(np.unique(seeds)) != set(range(len(cfg["labels"]) + 1)):
        raise ValueError(f"{sid} HMAT 播种标签缺失或超出范围")
    if not middle.any() or not mcp.any() or not scp.any() or np.any((left > 0) & (right > 0)):
        raise ValueError(f"{sid} 解剖掩膜为空或左右脑桥重叠")
    # 小脑中脚在扣除脑干后应为左右分离的两部分，避免把桥内组织纳入排除区。
    parts, count = ndimage.label(mcp, structure=np.ones((3, 3, 3)))
    if count != 2:
        raise ValueError(f"{sid} 小脑中脚连通区域数量异常：{count}")
    x_sides = [nib.affines.apply_affine(ref.affine, np.argwhere(parts == k))[:, 0] for k in (1, 2)]
    if not (any(x.max() < 0 for x in x_sides) and any(x.min() > 0 for x in x_sides)):
        raise ValueError(f"{sid} 小脑中脚未按半球分开")
    for side, mask in (("L", left), ("R", right)):
        xyz = nib.affines.apply_affine(ref.affine, np.argwhere(mask > 0))
        if not np.any(wm & (mask > 0)) or (xyz[:, 0].mean() > 0) != (side == "R"):
            raise ValueError(f"{sid} {side} 侧脑桥未与白质相交或方向异常")
    for name, array in {
        "wm": wm,
        "gm": gm,
        "seeds": seeds,
        "seeds_wm": seeds * white_edge,
        "seeds_gm": seeds * gray_edge,
        "CB": cb & ~stem,
        "brainstem": stem,
        "MCP": mcp,
        "SCP": scp,
    }.items():
        store(name, array)
    print(f"{sid} 解剖核查通过，播种体素 {np.count_nonzero(seeds)}，左、右脑桥体素 {left.sum()}、{right.sum()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sid", choices=cfg["subjects"])
    prepare(parser.parse_args().sid)
