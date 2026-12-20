"""路径解析：彻底去掉硬编码 /data/TCGR822，全部以副本根目录为基准。

优先级：显式参数 > 环境变量 > 副本根目录推导。
所有写入都落在副本目录内，绝不回写原版。
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent


class PathConfig:
    def __init__(self, root=None):
        self.root = Path(root).resolve() if root else ROOT

    # --- 数据 ---
    @property
    def train_data(self) -> Path:
        return Path(os.environ.get("TRAIN_DATA_PATH", self.root / "TencentGR_1k")).resolve()

    @property
    def eval_data(self) -> Path:
        return Path(os.environ.get("EVAL_DATA_PATH", self.root / "TencentGR_1k")).resolve()

    # --- 输出 ---
    @property
    def ckpt(self) -> Path:
        return Path(os.environ.get("TRAIN_CKPT_PATH", self.root / "output" / "checkpoints"))

    @property
    def logs(self) -> Path:
        return Path(os.environ.get("TRAIN_LOG_PATH", self.root / "output" / "logs"))

    @property
    def tf_events(self) -> Path:
        return Path(os.environ.get("TRAIN_TF_EVENTS_PATH", self.logs / "tf_events"))

    @property
    def eval_results(self) -> Path:
        return Path(os.environ.get("EVAL_RESULT_PATH", self.root / "output" / "eval_results"))

    @property
    def run_dir(self) -> Path:
        return Path(os.environ.get("TCGR_RUN_DIR", self.root / "runs"))

    def ensure(self):
        for p in (self.ckpt, self.logs, self.tf_events, self.eval_results, self.run_dir):
            p.mkdir(parents=True, exist_ok=True)
        return self

    def assert_inside_root(self, p):
        """防御：确认写入目标位于副本根目录内，防止软链接/.. 逃逸导致回写原版。"""
        rp = Path(p).resolve()
        try:
            rp.relative_to(self.root)
        except ValueError:
            raise RuntimeError(f"拒绝写入副本外部路径: {rp} (root={self.root})")
        return rp

    def summary(self) -> dict:
        return {
            "root": str(self.root),
            "train_data": str(self.train_data),
            "eval_data": str(self.eval_data),
            "ckpt": str(self.ckpt),
            "logs": str(self.logs),
            "eval_results": str(self.eval_results),
            "run_dir": str(self.run_dir),
        }
