"""使用仓库自带 checkpoint 对三个 FiLMMeD 后端执行最小端到端推理。"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys


# 三个实现包含同名模块，必须放在独立子进程中加载，避免模块缓存互相覆盖。
REPOSITORY_ROOT = Path(__file__).resolve().parent


def _run_isolated(branch: str, script: str) -> None:
    """在指定实现目录运行推理脚本，并把子进程结果直接输出到当前终端。

    输入为实现目录名与 Python 脚本文本；成功时无返回值，失败时抛出
    ``CalledProcessError``，由命令行向调用者返回非零退出码。
    """
    environment = os.environ.copy()
    existing_python_path = environment.get("PYTHONPATH", "")
    environment["PYTHONPATH"] = os.pathsep.join(
        path
        for path in (str(REPOSITORY_ROOT), existing_python_path)
        if path
    )
    subprocess.run(
        [sys.executable, "-c", script],
        cwd=REPOSITORY_ROOT / branch,
        env=environment,
        check=True,
    )


def _run_pomo_backend(branch: str, num_instances: int) -> None:
    """运行 MTPOMO 或 MVMoE 的随机 MDVRP50 推理。

    输入为后端目录名和实例数；函数使用官方 MDVRP50 checkpoint，关闭
    数据增强与微调，并由仓库原生 ``VRPTester`` 输出平均路线成本。
    """
    script = f'''
import random

import numpy as np
import torch

import test as config

seed = 1234
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)

config.env_params.update({{
    "problem_type": "MDVRP",
    "problem_size": 50,
    "pomo_size": 52,
    "depot_size": 3,
}})
config.tester_params.update({{
    "random_problems": True,
    "num_random_problems": {num_instances},
    "test_batch_size": {num_instances},
    "augmentation_type": "1",
    "aug_batch_size": {num_instances},
    "enable_finetuning": False,
    "use_autocast": False,
}})
config.tester_params["model_load"] = {{
    "path": "./checkpoints/MDVRP50/",
    "epoch": 300,
}}

tester = config.Tester(
    env_params=config.env_params,
    model_params=config.model_params,
    tester_params=config.tester_params,
)
tester.run()
'''
    _run_isolated(branch, script)


def _run_cada(num_instances: int) -> None:
    """运行 FiLMMeD-CaDA† 的合成 CVRP20 推理。

    输入为实例数；函数加载带 ReLD 的 VRP50 官方 checkpoint，在较小的
    20 节点合成实例上验证环境、编码器、解码器和奖励计算的完整链路。
    """
    script = f'''
from pathlib import Path
import random
from types import SimpleNamespace
import warnings

import numpy as np
import torch
import yaml

warnings.filterwarnings(
    "ignore",
    message="pkg_resources is deprecated as an API.*",
    category=UserWarning,
)

from envs.mtvrp import MTVRPEnv
from model import VRPModel

seed = 7
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
torch.cuda.set_device(0)
torch.set_default_tensor_type("torch.cuda.FloatTensor")

with Path("config.yaml").open("r", encoding="utf-8") as stream:
    model_params = dict(yaml.safe_load(stream)["model_params"])
model_params["sqrt_embedding_dim"] = model_params["embedding_dim"] ** 0.5
model_params["use_reld"] = True

args = SimpleNamespace(
    model_params=model_params,
    trainer_params={{"po_B": None}},
)
environment = MTVRPEnv(
    generator_params={{"num_loc": 20, "variant_preset": "cvrp"}}
)
model = VRPModel(args)
checkpoint = torch.load(
    Path("checkpoints/VRP50/FiLMMeD-CaDA†/checkpoint-300.pt"),
    map_location="cuda",
)
model.load_state_dict(checkpoint["model_state_dict"], strict=True)
model.eval()

with torch.inference_mode():
    tensor_dict = environment.reset(batch_size={num_instances})
    output = model(tensor_dict, environment)
reward = output["reward"].view(-1, {num_instances})
best_cost = -reward.max(dim=0).values
print("CaDA-ReLD CVRP20 best costs:", [round(value, 3) for value in best_cost.tolist()])
'''
    _run_isolated("CaDA", script)


def parse_args() -> argparse.Namespace:
    """解析命令行参数并返回后端选择与随机实例数。"""
    parser = argparse.ArgumentParser(
        description="运行 FiLMMeD 三个后端的最小 checkpoint 推理。"
    )
    parser.add_argument(
        "--backend",
        choices=("all", "mtpomo", "mvmoe", "cada"),
        default="all",
        help="需要复现的实现后端，默认依次运行全部后端。",
    )
    parser.add_argument(
        "--num-instances",
        type=int,
        default=2,
        help="每个后端生成的随机实例数，默认 2。",
    )
    return parser.parse_args()


def main() -> None:
    """根据命令行选择依次运行后端，并向终端输出端到端推理结果。"""
    args = parse_args()
    if args.backend in ("all", "mtpomo"):
        print("\n[MTPOMO] 随机 MDVRP50", flush=True)
        _run_pomo_backend("MTPOMO", args.num_instances)
    if args.backend in ("all", "mvmoe"):
        print("\n[MVMoE] 随机 MDVRP50", flush=True)
        _run_pomo_backend("MVMoE", args.num_instances)
    if args.backend in ("all", "cada"):
        print("\n[CaDA-ReLD] 合成 CVRP20", flush=True)
        _run_cada(args.num_instances)


if __name__ == "__main__":
    main()
