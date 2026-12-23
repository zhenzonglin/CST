"""只使用临时目录和模拟子进程，测试分卡、失败隔离、串行写表与停止。"""
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import contextlib
import io

project = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project / "scripts"))
import control


class TestScheduler(unittest.TestCase):
    def test_devices(self):
        self.assertEqual(control.gpu_devices(2, None), ["0", "1"])
        self.assertEqual(control.gpu_devices(2, "6,2,4"), ["6", "2"])
        self.assertEqual(control.gpu_devices(1, "GPU-a,GPU-b"), ["GPU-a"])
        for count, allowed in [(0, None), (True, None), (2, "0"), (2, "1,1"), (1, "-1"), (1, "")]:
            with self.assertRaises(ValueError):
                control.gpu_devices(count, allowed)

    def simulate(self, interrupt=False):
        with tempfile.TemporaryDirectory(dir=project/".runtime") as tmp:
            base = Path(tmp)
            scripts = base/"scripts"
            scripts.mkdir()
            # 两个子进程真实运行，模拟任务以环境变量识别设备。
            for stage in control.runtime["steps"]:
                (scripts / (stage + ".py")).write_text("""
from pathlib import Path
import os, sys, time
sid = sys.argv[1]
step = Path(__file__).stem
card = os.environ["CUDA_VISIBLE_DEVICES"]
assert card in ("6", "2")
with open("events", "a") as f:
    print(sid, step, card, file=f)
if step == "prepare":
    Path("started-"+card).touch()
    until = time.monotonic()+3
    while len(list(Path(".").glob("started-*"))) < 2:
        assert time.monotonic()<until
        time.sleep(0.01)
    if Path("wait").exists():
        time.sleep(15)
if step == "track" and sid == "fail":
    raise SystemExit(8)
if step == "report":
    # 若两个报告进程同时进入写表，会在此处失败。
    with open("writing", "x"):
        time.sleep(0.18)
        with open("rows", "a") as f:
            print(sid, file=f)
    Path("writing").unlink()
""")
            state = dict(follow=True, token="test", total=5, done=0, failures={}, phase="running", current="")
            ids = ["already", "a", "b", "fail", "c"]
            devices = control.gpu_devices(2, "6,2")
            if interrupt:
                (base/"wait").touch()
                timer = threading.Timer(1, lambda: (base/"stop-test").touch())
                timer.start()
            with patch.multiple(control, root=base, logs=base, state_file=base/"state.json",
                                paths={"work": base, "inputs": base}, grace=0.2,
                                cohort={"min_free_gb": 0, "poll_seconds": 0.1},
                                filtered=lambda s: False, reported=lambda ids: {"already"},
                                ready=lambda s: True), (base/"lock").open("w") as lock, (base/"run").open("w") as log:
                code = control.execute(state, ids, control.runtime["steps"], devices, sys.executable, lock, log)
            events = [line.split() for line in (base/"events").read_text().splitlines()]
            if interrupt:
                timer.join()
                self.assertEqual((code, state["phase"]), (143, "stopped"))
                self.assertEqual({e[2] for e in events}, {"6", "2"})
                self.assertFalse((base/"rows").exists())
                return
            self.assertEqual(code, 1)  # 故意令一人在追踪阶段失败。
            self.assertEqual(state["done"], 4)
            self.assertEqual(state["failures"], {"fail": {"step": "track", "exit_code": 8}})
            self.assertCountEqual((base/"rows").read_text().splitlines(), ["a", "b", "c"])
            self.assertFalse(any(x[0] == "already" for x in events))
            self.assertEqual({x[2] for x in events[:2]}, {"6", "2"})
            for sid in ["a", "b", "c"]:
                self.assertEqual(len({x[2] for x in events if x[0] == sid}), 1)
                self.assertEqual([x[1] for x in events if x[0] == sid], control.runtime["steps"])

    def test_fresh_plan(self):
        # 空队列演练，不写真实输入或旧结果。只模拟已完整迁入的 943 名被试。
        cohort = {str(i): {} for i in range(943)}
        args = SimpleNamespace(steps=None, subjects=None, follow=True, plan=True)
        out = io.StringIO()
        with patch.multiple(control, manifest=cohort, reported=lambda _: set(),
                            ready=lambda _: True), contextlib.redirect_stdout(out):
            self.assertEqual(control.start(args), 0)
        self.assertIn("已完成 0 人，就绪未处理 943 人，等待输入 0 人", out.getvalue())

    def test_parallel(self):
        self.simulate()

    def test_stop(self):
        self.simulate(interrupt=True)


if __name__ == "__main__":
    unittest.main()
