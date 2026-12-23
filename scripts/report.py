"""核验六来源结果，按被试发布黑底冠状位和三维纤维图、质控行及队列汇总。"""

import json
import os
import sys

# 只使用离屏渲染。追踪使用的 CUDA 设备不承担图形窗口渲染。
os.environ.update(EGL_PLATFORM="surfaceless", LIBGL_ALWAYS_SOFTWARE="1", MPLBACKEND="Agg")

import nibabel as nib
import numpy as np
import pandas as pd
from matplotlib import colors as mcolors, pyplot as plt
from matplotlib.lines import Line2D
from nibabel.processing import resample_from_to
from PIL import Image
from scipy import ndimage
from vtkmodules import vtkCommonCore as core, vtkCommonDataModel as geo, vtkFiltersCore as filters
from vtkmodules import vtkRenderingCore as render, vtkRenderingOpenGL2 as gl
from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray, vtk_to_numpy

from common import cfg, paths, subject_input


def coronal_center(left, right):
    """冠状位沿后至前排序。左右掩膜等权取前后向中心，优先选择两侧均有组织的层面。"""
    areas = np.array([a.sum(axis=(0, 2)) for a in (left, right)])
    if not areas.sum(axis=1).all():
        raise ValueError("冠状位定位所需的个体解剖掩膜为空")
    indices = np.arange(areas.shape[1])
    center = np.mean([np.average(indices, weights=a) for a in areas])
    valid = indices[np.all(areas > 0, axis=0)]
    if not len(valid):
        valid = indices[np.any(areas > 0, axis=0)]
    return int(valid[np.argmin(abs(valid - center))])


def coronal_streamlines(subject, ref, options):
    """核对全量 TRK 和经过图。仅为可视化做可复现的分层抽样。"""
    folder = paths["results"] / subject
    rows = pd.read_csv(folder / "counts.tsv", sep="\t", dtype={"subject": str})
    lines = []
    for row in rows.itertuples():
        label = f"{row.side}_{row.origin}"
        trk = nib.streamlines.load(str(folder / f"{label}.trk"))
        image = nib.load(folder / f"{label}_visits.nii.gz")
        if (len(trk.streamlines) != row.kept
                or not np.array_equal(trk.header["dimensions"], ref.shape)
                or not np.allclose(trk.header["voxel_to_rasmm"], ref.affine)
                or image.shape != ref.shape or not np.allclose(image.affine, ref.affine)):
            raise ValueError(f"{subject} {label} 计数或影像空间不一致")
        counts = np.asarray(image.dataobj)
        peak = counts.max()
        if counts.min() < 0 or not (0 < peak <= row.kept or peak == row.kept == 0):
            raise ValueError(f"{subject} {label} 经过体素图计数异常")
        rng = np.random.default_rng([options["random_seed"], int(subject), cfg["labels"].index(label)])
        n = min(row.kept, options["max_streamlines"])
        for index in rng.choice(row.kept, n, replace=False):
            lines.append((trk.streamlines[int(index)].copy(), options["colors"][row.origin]))
    # 两张图共用同一批流线，打乱绘制顺序以免一个来源总覆盖其余来源。
    np.random.default_rng(options["random_seed"]).shuffle(lines)
    return lines


def longest_brainstem(stem):
    """逐层求个体脑干最大连通区的头脚向跨度。跨度并列取面积更大者。"""
    candidates = []
    for y in np.flatnonzero(stem.any(axis=(0, 2))):
        labels, _ = ndimage.label(stem[:, y, :], structure=np.ones((3, 3)))
        index = np.bincount(labels.ravel())[1:].argmax() + 1
        _, z = np.nonzero(labels == index)
        candidates.append((int(np.ptp(z)) + 1, len(z), int(y)))
    if not candidates:
        raise ValueError("个体脑干掩膜为空")
    return max(candidates)[2]


def fiber_layers(lines, layers, xlim, zlim, settings):
    """在原始 RAS 毫米坐标中构造整条三维管线，保留管线间的真实前后遮挡。"""
    if not lines:
        return [None] * len(layers)
    lengths = np.asarray([len(points) for points, _ in lines], dtype=np.int64)
    xyz = np.concatenate([points for points, _ in lines]).astype(np.float32)
    rgb = np.repeat([mcolors.to_rgb(color) for _, color in lines], lengths, axis=0)
    coords = core.vtkPoints()
    coords.SetData(numpy_to_vtk(xyz, deep=True))
    cells = geo.vtkCellArray()
    cells.SetData(numpy_to_vtkIdTypeArray(np.r_[0, lengths.cumsum()], deep=True),
                  numpy_to_vtkIdTypeArray(np.arange(len(xyz), dtype=np.int64), deep=True))
    poly = geo.vtkPolyData()
    poly.SetPoints(coords)
    poly.SetLines(cells)
    tube = filters.vtkTubeFilter()
    tube.SetInputData(poly)
    tube.SetNumberOfSides(settings['tube_sides'])
    tube.SetRadius(settings['tube_radius_mm'])
    tube.CappingOn()
    mapper = render.vtkPolyDataMapper()
    mapper.SetInputConnection(tube.GetOutputPort())
    mapper.SetColorModeToDirectScalars()
    mapper.SetScalarModeToUsePointData()
    actor = render.vtkActor()
    actor.SetMapper(mapper)
    material = actor.GetProperty()
    material.SetInterpolationToPhong()
    material.SetAmbient(settings['ambient'])
    material.SetDiffuse(settings['diffuse'])
    material.SetSpecular(settings['specular'])
    material.SetSpecularPower(22)
    scene = render.vtkRenderer()
    scene.SetBackground(0, 0, 0)
    scene.SetBackgroundAlpha(0)
    scene.AddActor(actor)
    # 从后向前观察。水平向右为 +x，向上为 +z，和底图采用同一神经学方向。
    x, z = np.mean(xlim), np.mean(zlim)
    camera = scene.GetActiveCamera()
    camera.SetFocalPoint(x, 0, z)
    camera.SetPosition(x, -500, z)
    camera.SetViewUp(0, 0, 1)
    camera.ParallelProjectionOn()
    camera.SetParallelScale(np.ptp(zlim) / 2)
    camera.SetClippingRange(200, 800)
    width = round(6 * settings['dpi'] * settings['render_scale'])
    height = round(width * np.ptp(zlim) / np.ptp(xlim))
    win = gl.vtkEGLRenderWindow()
    win.SetShowWindow(False)
    win.SetOffScreenRendering(1)
    win.SetAlphaBitPlanes(1)
    win.SetMultiSamples(0)
    win.SetSize(width, height)
    win.AddRenderer(scene)
    overlays = []
    try:
        for y in layers:
            # 层面附近略亮；层外纤维保留完整，不改变任何端点或轨迹坐标。
            weight = np.exp(-0.5 * ((xyz[:, 1] - y) / settings['depth_sigma_mm']) ** 2)
            floor = settings['distant_brightness']
            scalar = (rgb * (floor + (1 - floor) * weight[:, None]) * 255).astype(np.uint8)
            poly.GetPointData().SetScalars(numpy_to_vtk(scalar, deep=True))
            poly.Modified()
            win.Render()
            image = render.vtkWindowToImageFilter()
            image.SetInput(win)
            image.SetInputBufferTypeToRGBA()
            image.ReadFrontBufferOff()
            image.ShouldRerenderOff()
            image.Update()
            rgba = vtk_to_numpy(image.GetOutput().GetPointData().GetScalars()).reshape(height, width, 4)
            if not rgba[:, :, 3].any() or rgba[:, :, 3].all():
                raise ValueError("三维纤维层透明度校验失败")
            overlays.append(rgba.copy())
    finally:
        win.Finalize()
    return overlays


def render_coronal(subject, output):
    """左内囊后肢，右脑干连续头脚跨度最大的冠状切片。两侧均叠加完整流线。"""
    options = cfg["report"]
    anatomy = paths["anatomy"] / subject
    ref = nib.load(anatomy / "t1_brain.nii.gz")
    brain = nib.as_closest_canonical(ref, enforce_diag=True)
    t1 = nib.as_closest_canonical(nib.load(subject_input(subject) / "t1.nii.gz"), enforce_diag=True)
    dx, dy, dz = np.diag(brain.affine)[:3]

    def mask(name):
        img = nib.as_closest_canonical(nib.load(anatomy / f"{name}.nii.gz"))
        if img.shape != brain.shape or not np.allclose(img.affine, brain.affine):
            raise ValueError(f"{subject} {name} 掩膜与个体脑网格不一致")
        return np.asarray(img.dataobj)

    atlas = mask("JHU")
    plic = coronal_center(*(atlas == i for i in options["plic_labels"]))
    stem = longest_brainstem(mask("brainstem") > 0)
    layers = [plic, stem]
    planes = brain.affine[1, 3] + np.asarray(layers) * dy
    lines = coronal_streamlines(subject, ref, options)
    volume = np.asarray(brain.dataobj)
    low, high = np.percentile(volume[volume > 0], options["intensity_percentiles"])
    xx, zz = np.nonzero(np.any(volume[:, layers, :] > 0, axis=1))
    xlim = np.array([xx.min(), xx.max()]) * dx + brain.affine[0, 3]
    zlim = np.array([zz.min(), zz.max()]) * dz + brain.affine[2, 3]
    # 在两张真实切片和全部展示纤维的联合范围外留白，杜绝截掉皮层分支或延髓尾端。
    if lines:
        points = np.concatenate([p for p, _ in lines])
        xlim = np.array([min(xlim[0], points[:, 0].min()), max(xlim[1], points[:, 0].max())])
        zlim = np.array([min(zlim[0], points[:, 2].min()), max(zlim[1], points[:, 2].max())])
    pad = options['margin_mm']
    xlim += [-pad, pad]
    zlim += [-pad, pad]
    overlays = fiber_layers(lines, planes, xlim, zlim, options)
    height = 6 * np.ptp(zlim) / np.ptp(xlim)
    bg = options['background']
    fig = plt.figure(figsize=(12, height + 0.58), facecolor=bg)
    try:
        for j, y in enumerate(planes):
            # 直接在 0.7 mm 个体 T1 上采样指定 RAS y 坐标，不作全脑投影或厚层平均。
            affine = t1.affine.copy()
            affine[1, 3] = y
            grid = ((t1.shape[0], 1, t1.shape[2]), affine)
            gray = resample_from_to(t1, grid, order=1).get_fdata()[:, 0, :]
            roi = resample_from_to(brain, grid, order=1).get_fdata()[:, 0, :]
            gray[roi <= low * 0.5] = 0
            bounds = []
            for axis in (0, 2):
                bounds.extend(affine[axis, 3] + affine[axis, axis] * np.array([-0.5, t1.shape[axis] - 0.5]))
            ax = fig.add_axes([j / 2, 0.62 / (height + 0.62), 0.5, height / (height + 0.62)])
            gray = np.clip((gray - low) / (high - low), 0, 1) * options["max_gray"]
            ax.imshow(gray.T, cmap="gray", vmin=0, vmax=1, origin="lower",
                      interpolation="lanczos", extent=bounds)
            if overlays[j] is not None:
                ax.imshow(overlays[j], origin='lower', interpolation='lanczos', extent=[*xlim, *zlim],
                          alpha=options['tube_alpha'])
            ax.set(xlim=xlim, ylim=zlim, aspect='equal')
            ax.set_axis_off()
        handles = [Line2D([], [], color=c, linewidth=3, label=o) for o, c in options['colors'].items()]
        fig.legend(handles=handles, loc='center', bbox_to_anchor=(0.5, 0.31 / (height + 0.58)),
                   ncol=len(handles), frameon=False, labelcolor=options['legend_text'], fontsize=13,
                   handlelength=1.35, handletextpad=0.55, columnspacing=2.0)
        fig.savefig(output, format='png', dpi=options['dpi'], facecolor=bg)
    finally:
        plt.close(fig)
    return {'plic_y_index': plic, 'brainstem_y_index': stem}


def validated_counts(sid):
    """核对逐侧逐来源计数和已发布的双 Oracle 记录，空束保留为零。"""
    folder = paths["results"] / sid
    fr = pd.read_csv(folder / "counts.tsv", sep="\t", dtype={"subject": str})
    labels = fr.side + "_" + fr.origin
    if len(fr) != len(cfg["labels"]) or set(labels) != set(cfg["labels"]) or not (fr.subject == sid).all():
        raise ValueError(f"{sid} 分组缺失或重复")
    if not (
        (fr.kept + fr.offline_rejected == fr.anatomy_kept)
        & (fr.excluded + fr.anatomy_kept == fr.ipsi_pons)
        & (fr.ipsi_pons <= fr.length_pass)
        & (fr.length_pass <= fr.seeds)
        & (fr.online_stops <= fr.online_checked)
        & (fr.online_checked <= fr.seeds)
        & (fr.half1 + fr.half2 == fr.kept)
        & (fr.split_dice.isna() == (fr.kept == 0))
    ).all():
        raise ValueError(f"{sid} 各步骤计数无法相互核对")
    check = json.loads((folder / "checks.json").read_text())
    if (check["subject"] != sid or check["settings"] != cfg["filter"]
            or check["attempts"] != fr.seeds.sum() or check["kept"] != fr.kept.sum()
            or check["anatomy_kept"] != fr.anatomy_kept.sum() or check["oracle_stops"] != fr.online_stops.sum()):
        raise ValueError(f"{sid} 筛选核验记录与统计不一致")
    return fr


def summarize(rows):
    """保留原汇总表的分组、合并分母和空值定义。"""
    fields = ["seeds", "online_checked", "online_stops", "length_pass", "ipsi_pons", "excluded",
              "anatomy_kept", "offline_rejected", "kept", "reached_voxels", "seed_voxels"]
    values = rows.assign(combinations=1, detected=(rows.kept > 0).astype(int))
    groups = [pd.Series("All", index=rows.index), rows.subject, rows.side, rows.origin,
              rows.side + "_" + rows.origin]
    parts = []
    for group in groups:
        split = values.groupby(group.rename("group"), sort=False)
        table = split[["combinations", "detected", *fields]].sum()
        table["median_split_dice"] = split["split_dice"].median()
        parts.append(table)
    summary = pd.concat(parts).reset_index()
    summary["kept_per_1000"] = 1000 * summary.kept / summary.seeds.replace(0, np.nan)
    summary["offline_pass_pct"] = 100 * summary.kept / summary.anatomy_kept.replace(0, np.nan)
    summary["seed_voxel_coverage"] = summary.reached_voxels / summary.seed_voxels.replace(0, np.nan)
    return summary.round(6)


def quality_row(sid, frame, summary, planes):
    """每人一行，分别记录两侧各来源的播种、保留、每千次保留数和分半 Dice。"""
    total = summary.loc[summary.group == sid].iloc[0].to_dict()
    total.pop("group")
    row = dict(subject=sid, **total)
    for side in "LR":
        for origin in cfg["report"]["colors"]:
            part = frame[(frame.side == side) & (frame.origin == origin)].iloc[0]
            for metric in ("seeds", "kept", "per_1000", "split_dice"):
                row[f"{side}_{origin}_{metric}".lower()] = part[metric]
    row.update(planes)
    return row


def publish_table(table, path, sep):
    # 新行先写入同目录的临时文件，再原子替换。查看结果时始终读到完整表格。
    temp = path.with_name("." + path.name + ".tmp")
    table.to_csv(temp, sep=sep, index=False, lineterminator="\n")
    temp.replace(path)


def report_one(sid):
    """先发布该人的图和累积统计，最后以 quality.csv 的被试行标记完成。"""
    out = paths["results"]
    folder = out / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    frame = validated_counts(sid)
    image = folder / f"tracts_{sid}.png"
    pending = out / f".tracts_{sid}.png"
    planes = render_coronal(sid, pending)
    with Image.open(pending) as png:
        png.verify()

    detail = out / "by_subject.tsv"
    quality = folder / "quality.csv"
    rows = frame
    if detail.exists():
        old = pd.read_csv(detail, sep="\t", dtype={"subject": str}, float_precision="round_trip")
        if sid in old.subject.values:
            # 重新报告时保留逐人表的原有次序，避免重复插入。
            position = old.index[old.subject == sid][0]
            old = old[old.subject != sid]
            rows = pd.concat([old.iloc[:position], frame, old.iloc[position:]], ignore_index=True)
        else:
            rows = pd.concat([old, frame], ignore_index=True)
    summary = summarize(rows)
    record = quality_row(sid, frame, summary, planes)
    wide = pd.DataFrame([record])
    if quality.exists():
        # 以字符串保留原有行的表示及顺序。重复报告只更新本人的原行。
        previous = pd.read_csv(quality, dtype=str, keep_default_na=False)
        if list(previous) != list(wide) or previous.subject.duplicated().any():
            raise ValueError("quality.csv 列名不匹配或存在重复被试，请检查原表")
        order = list(dict.fromkeys([*previous.subject, sid]))
        others = previous[previous.subject != sid]
        if not others.empty:
            wide = pd.concat([others, wide], ignore_index=True)
            wide = wide.set_index("subject").loc[order].reset_index()
    pending.replace(image)
    publish_table(rows, detail, "\t")
    publish_table(summary, out / "summary.tsv", "\t")
    publish_table(wide, quality, ",")
    print(f"{sid} 已发布冠状位图及质控行，最终保留 {frame.kept.sum()} 条，累计 {len(wide)} 人", flush=True)


if __name__ == "__main__":
    requested = sys.argv[1:] or [s for s in cfg["subjects"] if (paths["results"] / s / "checks.json").exists()]
    if not requested or not set(requested) <= set(cfg["subjects"]):
        raise SystemExit("没有可报告的有效被试")
    if set(cfg["labels"]) != {f"{side}_{name}" for name in cfg["report"]["colors"] for side in "LR"}:
        raise ValueError("颜色配置与皮层标签不匹配")
    for subject in dict.fromkeys(requested):
        report_one(subject)
