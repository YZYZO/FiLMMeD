"""验证 FiLMMeD 复现环境、核心生成器和预训练权重的最小可用性。"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import unittest
import warnings

import numpy as np
import torch


# 仓库根目录用于定位三个实现分支、数据生成器和 checkpoint。
REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))


class EnvironmentSmokeTest(unittest.TestCase):
    """在不启动完整训练或评测的前提下验证复现所需的关键链路。"""

    def _run_branch_script(self, branch: str, script: str) -> None:
        """在指定实现目录运行隔离脚本，并将失败输出合并进测试错误信息。

        输入为实现目录名和 Python 脚本文本；成功时无返回值，失败时由
        ``unittest`` 输出子进程的标准输出与错误输出。
        """
        environment = os.environ.copy()
        existing_python_path = environment.get("PYTHONPATH", "")
        environment["PYTHONPATH"] = os.pathsep.join(
            path
            for path in (str(REPOSITORY_ROOT), existing_python_path)
            if path
        )

        result = subprocess.run(
            [sys.executable, "-c", script],
            cwd=REPOSITORY_ROOT / branch,
            env=environment,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            result.returncode,
            0,
            msg=f"{branch} smoke 失败：\n{result.stdout}\n{result.stderr}",
        )

    def test_cuda_and_core_packages(self) -> None:
        """验证固定依赖版本能够导入，并确认 CUDA 可识别当前显卡。"""
        import einops  # noqa: F401
        import pandas  # noqa: F401
        import scipy  # noqa: F401
        import tensordict  # noqa: F401
        import yaml  # noqa: F401

        # TorchRL 0.1.1 导入 pkg_resources 时会产生已知弃用提示。
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            import torchrl  # noqa: F401

        self.assertEqual(torch.__version__, "2.0.1+cu118")
        self.assertEqual(np.__version__, "1.24.4")
        self.assertTrue(torch.cuda.is_available(), "CUDA 版 PyTorch 未识别到显卡")
        self.assertIn("NVIDIA", torch.cuda.get_device_name(0).upper())

    def test_shared_problem_generator(self) -> None:
        """生成小批量 MDVRP 实例，并验证共享生成器的主要张量形状。"""
        from VRProblemDef import get_random_problems_mixed

        generated = get_random_problems_mixed(
            batch_size=2,
            problem_size=20,
            depot_size=3,
            problem_type="MDVRP",
        )
        depot_xy, node_xy, node_demand = generated[:3]

        self.assertEqual(depot_xy.shape, (2, 3, 2))
        self.assertEqual(node_xy.shape, (2, 20, 2))
        self.assertEqual(node_demand.shape, (2, 20))
        self.assertTrue(torch.isfinite(node_demand).all())

    def test_mtpomo_checkpoint(self) -> None:
        """构建 MTPOMO 模型并严格加载 MDVRP50 官方 checkpoint。"""
        script = r'''
import torch
from VRPModel import VRPModel

model_params = {
    "embedding_dim": 128,
    "sqrt_embedding_dim": 128 ** 0.5,
    "encoder_layer_num": 6,
    "qkv_dim": 16,
    "head_num": 8,
    "logit_clipping": 10,
    "ff_hidden_dim": 512,
    "eval_type": "argmax",
    "norm": "instance",
    "use_film": True,
}
checkpoint = torch.load(
    "checkpoints/MDVRP50/checkpoint-300.pt",
    map_location="cpu",
)
VRPModel(**model_params).load_state_dict(checkpoint["model_state_dict"], strict=True)
'''
        self._run_branch_script("MTPOMO", script)

    def test_mvmoe_checkpoint(self) -> None:
        """构建 MVMoE 模型并严格加载 MDVRP50 官方 checkpoint。"""
        script = r'''
import torch
from VRPModel import MOEModel

model_params = {
    "model_type": "MOE",
    "embedding_dim": 128,
    "sqrt_embedding_dim": 128 ** 0.5,
    "encoder_layer_num": 6,
    "decoder_layer_num": 1,
    "qkv_dim": 16,
    "head_num": 8,
    "logit_clipping": 10,
    "ff_hidden_dim": 512,
    "num_experts": 4,
    "eval_type": "argmax",
    "norm": "instance",
    "norm_loc": "norm_last",
    "topk": 2,
    "expert_loc": ["Enc0", "Enc1", "Enc2", "Enc3", "Enc4", "Enc5", "Dec"],
    "routing_level": "node",
    "routing_method": "input_choice",
    "use_film": True,
}
checkpoint = torch.load(
    "checkpoints/MDVRP50/checkpoint-300.pt",
    map_location="cpu",
)
MOEModel(**model_params).load_state_dict(checkpoint["model_state_dict"], strict=True)
'''
        self._run_branch_script("MVMoE", script)

    def test_cada_checkpoints(self) -> None:
        """按 ReLD 开关分别严格加载 CaDA 普通版与增强版 checkpoint。"""
        script = r'''
from pathlib import Path
from types import SimpleNamespace

import torch
import yaml

from model import VRPModel

with Path("config.yaml").open("r", encoding="utf-8") as stream:
    model_params = yaml.safe_load(stream)["model_params"]
model_params["sqrt_embedding_dim"] = model_params["embedding_dim"] ** 0.5

for use_reld, checkpoint_path in (
    (False, Path("checkpoints/VRP50/FiLMMeD-CaDA/checkpoint-300.pt")),
    (True, Path("checkpoints/VRP50/FiLMMeD-CaDA†/checkpoint-300.pt")),
):
    current_params = dict(model_params)
    current_params["use_reld"] = use_reld
    args = SimpleNamespace(
        model_params=current_params,
        trainer_params={"po_B": None},
    )
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    VRPModel(args).load_state_dict(checkpoint["model_state_dict"], strict=True)
'''
        self._run_branch_script("CaDA", script)


if __name__ == "__main__":
    unittest.main(verbosity=2)
