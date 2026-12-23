"""CST 命令行调度。用项目内的同一套 Python 进行监测和分析。"""

import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import uuid

from common import cfg, cohort, catalog, fsl_paths, manifest, paths, ready, root

runtime = cfg["runtime"]
logs = paths["logs"]
state_file = logs / "state.json"
lock_file = logs / "pipeline.lock"
grace = float(runtime["stop_grace_seconds"])


def save(state, **updates):
    """原子发布进度，监测时不会读到半个 JSON。"""
    state.update(updates, updated=time.strftime("%F %T"))
    tmp = state_file.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(state_file)


def status():
    """只有当前项目的排他锁生效时，运行中状态才有效。"""
    if not lock_file.exists():
        return {"phase": "idle"}
    with lock_file.open() as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
            active = False
        except BlockingIOError:
            active = True
        state = json.loads(state_file.read_text()) if state_file.exists() else {"phase": "idle"}
        if not active and state["phase"] in ("running", "stopping"):
            state["phase"] = "interrupted"
    return state


def show(state, as_json=False):
    if as_json:
        print(json.dumps(state, ensure_ascii=False))
        return
    if state["phase"] == "idle":
        print("尚未启动")
        return
    print("{phase}  已完成 {done}/{total}  {current}  更新时间 {updated}".format(**state))
    if state.get("follow"):
        print("按人统计，失败", len(state["failures"]), "人", " ".join(state["failures"]))
    print("日志", state["log"], "退出码", state.get("exit_code", "—"))
    path = logs / Path(state["log"]).name
    if path.exists():
        with path.open("rb") as stream:
            stream.seek(max(0, path.stat().st_size - 1024))
            lines = stream.read().decode(errors="replace").strip().splitlines()
            if lines:
                print(lines[-1])


def stop():
    """停止请求只绑定本次运行标记，不向磁盘记录的 PID 发信号。"""
    state = status()
    if state["phase"] not in ("running", "stopping"):
        print("当前没有运行中的任务")
        return 0
    token = uuid.UUID(state["token"]).hex
    (logs / ("stop-" + token)).touch()
    deadline = time.monotonic() + grace + 5
    while time.monotonic() < deadline:
        now = status()
        if now.get("token") != token or now["phase"] not in ("running", "stopping"):
            show(now)
            return 0 if now.get("token") == token and now["phase"] in ("stopped", "completed") else 1
        time.sleep(0.2)
    raise SystemExit("停止尚未确认，请查看 ./status.sh 和运行日志")


def filtered(sid):
    """筛选的最后一步才会发布 checks.json。不能用追踪批次完成代替筛选完成。"""
    work = paths["work"] / sid
    folder = paths["results"] / sid
    record = folder / "checks.json"
    if not record.exists() or (paths["results"] / (".pending_" + sid)).exists():
        return False
    check = json.loads(record.read_text())
    batches = work / "completed.json"
    settings = work / "tracking.json"
    if not batches.is_file() or not settings.is_file():
        return False
    old = json.loads(settings.read_text())
    return (
        check["subject"] == sid and check["settings"] == cfg["filter"]
        and all(old[key] == cfg[key] for key in ("track", "network", "labels"))
        and check["tracking"] == hashlib.sha256(batches.read_bytes()).hexdigest()
        and json.loads(batches.read_text())["settings"] == hashlib.sha256(settings.read_bytes()).hexdigest()
        and all((folder / name).is_file() for name in
                ("counts.tsv", "oracle_scores.tsv", "audit.npz", "exclusions.tsv"))
        and all((folder / (name + suffix)).is_file()
                for name in cfg["labels"] for suffix in (".trk", "_visits.nii.gz"))
    )


def reported(subjects):
    """只有结果、质控行及对应的个体图都存在时，才跳过这个人。"""
    folder = paths["results"] / "figures"
    table = folder / "quality.csv"
    if not table.is_file():
        return set()
    with table.open(encoding="utf-8", newline="") as stream:
        ids = [r["subject"] for r in csv.DictReader(stream)]
    if len(set(ids)) != len(ids):
        raise ValueError("quality.csv 包含重复被试")
    done = set()
    for sid in set(ids).intersection(subjects):
        png = folder / f"tracts_{sid}.png"
        check = paths["results"] / sid / "checks.json"
        if (png.is_file() and png.stat().st_size and filtered(sid)
                and png.stat().st_mtime_ns >= check.stat().st_mtime_ns):
            done.add(sid)
    return done


def gpu_devices(count, visible):
    """按调度器已分配的设备顺序选卡。保留原编号或 UUID，不能扩大可见范围。"""
    if type(count) is not int or count < 1:
        raise ValueError("runtime.gpu_count 必须为正整数")
    if visible is None:
        return [str(i) for i in range(count)]
    allowed = [token.strip() for token in visible.split(",")]
    if (len(allowed) < count or len(set(allowed)) != len(allowed)
            or any(not x or x == "-1" for x in allowed)):
        raise ValueError("CUDA_VISIBLE_DEVICES 不足或无效，请核对 gpu_count 与设备分配")
    return allowed[:count]


def preflight(steps, devices, python):
    """启动前核对真实 CUDA 可见卡数，避免错误分配导致全队列连续失败。"""
    if "prepare" in steps:
        fsl_paths()
    if {"track", "filter"}.intersection(steps):
        check = ("import torch,sys; n=torch.cuda.device_count(); "
                 "print('PyTorch 可见 GPU 数',n); sys.exit(not torch.cuda.is_available() or n!=int(sys.argv[1]))")
        result = subprocess.run([python, "-IsB", "-c", check, str(len(devices))],
                                env={**os.environ, "CUDA_VISIBLE_DEVICES": ",".join(devices)})
        if result.returncode:
            raise SystemExit("项目内 PyTorch 未能识别申请的全部 GPU，请检查驱动与显卡数量")
    for step in steps:
        if not (root / "scripts" / (step + ".py")).is_file():
            raise SystemExit("找不到分析脚本 " + step)


def remaining_steps(sid, steps, follow):
    # 只有报告缺失时不重复筛选；手动重做则严格遵循用户指定的步骤。
    if follow and filtered(sid):
        return ["report"]
    return list(steps)


def launch(step, sid, device, python, lock, log):
    """单个进程从导入 torch 之前就只看到一张卡。各被试拥有独立进程组。"""
    print(time.strftime("%F %T"), f"GPU {device}", step, sid, file=log, flush=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=device,
               MPLCONFIGDIR=str(paths["work"] / ".matplotlib" / hashlib.sha256(device.encode()).hexdigest()[:12]))
    return subprocess.Popen(
        [python, "-EsBu", str(root / "scripts" / (step + ".py")), sid],
        cwd=root, stdin=subprocess.DEVNULL, stdout=log, stderr=log, env=env,
        start_new_session=True, pass_fds=(lock.fileno(),),
    )


def terminate(active):
    """同时停止本次调度的进程组，所有卡共用一次宽限期。"""
    processes = [task["proc"] for task in active.values() if task["proc"] is not None]
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for proc in processes:
            try:
                os.killpg(proc.pid, sig)
            except ProcessLookupError:
                pass
        if processes and sig == signal.SIGTERM:
            time.sleep(grace)
    for proc in processes:
        proc.wait()


def execute(state, subjects, steps, devices, python, lock, log):
    """一个调度器分发被试并写状态。每卡最多一人，全队列同时最多一个报告进程。"""
    request = logs / ("stop-" + state["token"])
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: request.touch())
    follow = state["follow"]
    active = {}
    code = 0
    try:
        done = reported(subjects) if follow else set()
        pending = [s for s in subjects if s not in done]
        save(state, pid=os.getpid(), done=len(done), devices=devices)
        check_after = 0
        waiting = ""
        while (pending or active) and not request.exists():
            # 回收子进程后再分配同一块 GPU，不会把同一被试交给两张卡。
            changed = False
            for device, task in list(active.items()):
                proc = task["proc"]
                if proc is None or proc.poll() is None:
                    continue
                sid, step = task["subject"], task["steps"].pop(0)
                task["proc"] = None
                changed = True
                if proc.returncode:
                    state["failures"][sid] = {"step": step, "exit_code": proc.returncode}
                    print(f"GPU {device} {sid} {step} 失败，见上方日志", file=log, flush=True)
                    del active[device]
                    if not follow:
                        code = 1
                        pending.clear()
                else:
                    if not follow or step == "report":
                        state["done"] += 1
                    if not task["steps"]:
                        del active[device]

            # 没有就绪被试时延迟轮询，但仍及时处理其他卡的进度和停止请求。
            for device in devices:
                if request.exists():
                    break
                if device not in active:
                    if not pending or time.monotonic() < check_after:
                        continue
                    sid = pending[0]
                    if follow:
                        waiting = "等待完整输入"
                        source = paths["inputs"]
                        if not source.is_dir():
                            sid = None
                        elif min(shutil.disk_usage(p).free for p in (root, source)) < cohort["min_free_gb"] * 1e9:
                            waiting, sid = "等待磁盘空间", None
                        else:
                            sid = next((s for s in pending if ready(s)), None)
                        if sid is None:
                            check_after = time.monotonic() + float(cohort["poll_seconds"])
                            continue
                    pending.remove(sid)
                    active[device] = dict(subject=sid, steps=remaining_steps(sid, steps, follow), proc=None)
                    changed = True
                task = active[device]
                if task["proc"] is not None:
                    continue
                step = task["steps"][0]
                # report 会写 quality.csv、summary.tsv、by_subject.tsv，必须串行。
                if step == "report" and any(t["proc"] is not None and t["steps"][0] == step
                                            for t in active.values()):
                    continue
                task["proc"] = launch(step, task["subject"], device, python, lock, log)
                changed = True
            running = {d: {"subject": t["subject"], "step": t["steps"][0],
                           "pid": t["proc"].pid if t["proc"] is not None else None}
                       for d, t in active.items()}
            current = " | ".join(f"GPU {d} {r['step']} {r['subject']}" +
                                 ("" if r["pid"] else " 排队") for d, r in running.items())
            current = current or (waiting if pending else "队列结束")
            if changed or current != state["current"]:
                save(state, current=current, active=running)
            if active or pending:
                time.sleep(0.3)
        if request.exists():
            save(state, phase="stopping")
            code = 143
        elif state["failures"]:
            code = 1
    except Exception as error:
        print("调度失败", repr(error), file=log, flush=True)
        code = 1
    finally:
        terminate(active)
    phase = "stopped" if code == 143 else ("failed" if code else "completed")
    save(state, phase=phase, exit_code=code, active={})
    request.unlink(missing_ok=True)
    print(state["updated"], phase, "退出码", code, file=log, flush=True)
    return code


def start(args):
    if not manifest:
        raise SystemExit(f"请随 HCP-YA 输入提供原始清单 {catalog}")
    steps = [s for s in runtime["steps"] if not args.steps or s in args.steps]
    if not steps or set(steps) - {"prepare", "track", "filter", "report"}:
        raise SystemExit("请检查步骤配置")
    if args.follow and (args.steps or steps != ["prepare", "track", "filter", "report"]
                        or float(cohort["poll_seconds"]) <= 0):
        raise SystemExit("--follow 需要依次执行四个步骤及正数轮询间隔")
    subjects = list(dict.fromkeys(args.subjects or manifest))
    if not args.follow and not args.subjects:
        if steps == ["report"]:
            subjects = [s for s in subjects if (paths["results"] / s / "checks.json").is_file()]
        elif not args.plan:
            raise SystemExit("全队列断点运行请用 --follow；手动执行请指定 --subjects")
    total = len(subjects) if args.follow else len(subjects) * len(steps)
    if not total:
        raise SystemExit("没有可处理的被试")
    try:
        devices = gpu_devices(runtime["gpu_count"], os.environ.get("CUDA_VISIBLE_DEVICES"))
    except ValueError as error:
        raise SystemExit(str(error))
    if args.plan:
        print("计划 GPU", ", ".join(devices), "每卡一人，公共报表串行更新")
        if args.follow:
            done = reported(subjects)
            available = [s for s in subjects if s not in done and ready(s)]
            print(f"清单 {total} 人，已完成 {len(done)} 人，就绪未处理 {len(available)} 人，"
                  f"等待输入 {total - len(done) - len(available)} 人")
            print("后续顺序", *steps, "首批就绪", *(available[:len(devices)] or ["无"]))
        else:
            print("被试人数", len(subjects), "顺序", *steps)
        return 0
    python = sys.executable
    if grace < 0 or float(runtime["monitor_seconds"]) <= 0:
        raise SystemExit("请核对 runtime.yaml 的等待时间")
    preflight(steps, devices, python)
    if {"track", "filter", "prepare"}.intersection(steps):
        subprocess.run([python, "-IB", str(root / "scripts/resources.py")], check=True)
    logs.mkdir(parents=True, exist_ok=True)
    with lock_file.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("已有任务运行，未重复启动。请查看 ./status.sh")
        token = uuid.uuid4().hex
        filename = "run_" + time.strftime("%Y%m%d_%H%M%S") + "_" + token[:8] + ".log"
        with (logs / filename).open("x") as log:
            state = dict(
                token=token,
                log=str(logs / filename),
                done=0,
                total=total,
                follow=args.follow,
                failures={},
                phase="running",
                current="准备启动",
                started=time.strftime("%F %T"),
            )
            save(state)
            # 后台模式继承锁，脱离控制终端。仅调度进程持有本轮停止请求。
            if not args.foreground:
                signal.signal(signal.SIGHUP, signal.SIG_IGN)
                pid = os.fork()
                if pid:
                    print("已启动", pid, state["log"])
                    return 0
                os.setsid()
                with open(os.devnull, "rb") as null:
                    os.dup2(null.fileno(), 0)
                for fd in (1, 2):
                    os.dup2(log.fileno(), fd)
            else:
                print("运行日志", state["log"])
            for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
                os.environ[key] = str(runtime["blas_threads"])
            os.environ["MPLBACKEND"] = "Agg"
            return execute(state, subjects, steps, devices, python, lock, log)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    run = actions.add_parser("start")
    run.add_argument("--follow", action="store_true", help="跟随下载目录，完整一人就分析并发布一人")
    run.add_argument("--subjects", nargs="+", choices=cfg["subjects"], metavar="ID")
    run.add_argument("--steps", nargs="+", choices=runtime["steps"])
    run.add_argument("--foreground", action="store_true", help="前台执行并返回分析退出码")
    run.add_argument("--plan", action="store_true", help="只打印任务计划")
    actions.add_parser("stop")
    monitor = actions.add_parser("status")
    monitor.add_argument("--json", action="store_true", help="输出机器可读的状态")
    monitor.add_argument("--watch", action="store_true", help="运行中定时刷新")
    args = parser.parse_args()
    if args.action == "start":
        return start(args)
    if args.action == "stop":
        return stop()
    while True:
        current = status()
        show(current, args.json)
        if not args.watch or current["phase"] not in ("running", "stopping"):
            return 0
        time.sleep(float(runtime["monitor_seconds"]))


if __name__ == "__main__":
    os.umask(0o077)
    sys.exit(main())
