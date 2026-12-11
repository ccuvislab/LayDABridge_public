"""
Helpers for distributed training.
"""

import io
import os
import socket
import platform

import blobfile as bf
import torch as th
import torch.distributed as dist

# Change this to reflect your cluster layout.
# The GPU for a given rank is (rank % GPUS_PER_NODE).
GPUS_PER_NODE = 8

SETUP_RETRY_COUNT = 3


def setup_dist(local_rank=0):
    """
    Setup a distributed process group.
    """
    local_rank = int(os.environ["LOCAL_RANK"])
    th.cuda.set_device(local_rank)
    
    # 根據作業系統自動切換初始化邏輯
    if platform.system() == "Windows":
        # ==========================================
        # Windows 環境：使用 Gloo + File Rendezvous
        # ==========================================
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        
        # 確保環境變數中【沒有】綁定網卡，放手讓 Gloo 自動偵測
        if "GLOO_SOCKET_IFNAME" in os.environ:
            del os.environ["GLOO_SOCKET_IFNAME"]
        
        # 維持使用本機檔案作為初始化集合點
        file_path = os.path.abspath("shared_env").replace("\\", "/")
        if os.path.exists("shared_env"):
            try:
                os.remove("shared_env")
            except Exception:
                pass
                
        dist.init_process_group(
            backend='gloo', 
            init_method=f"file:///{file_path}",
            rank=rank,
            world_size=world_size
        )
    else:
        # ==========================================
        # Linux / Unix 環境：使用原生的 NCCL + Env 
        # ==========================================
        dist.init_process_group(backend='nccl', init_method="env://")


def dev():
    """
    Get the device to use for torch.distributed.
    """
    if th.cuda.is_available():
        return th.device(f"cuda")
    return th.device("cpu")


def load_state_dict(path, **kwargs):
    """
    Load a PyTorch file
    """

    with bf.BlobFile(path, "rb") as f:
        data = f.read()

    return th.load(io.BytesIO(data), **kwargs)


def sync_params(params):
    """
    Synchronize a sequence of Tensors across ranks from rank 0.
    """
    for p in params:
        with th.no_grad():
            if platform.system() == "Windows":
                # Windows：繞過 leaf Variable in-place 操作的安全限制
                dist.broadcast(p.data, 0)
            else:
                # Linux：維持最高效的標準 Tensor 同步寫法
                dist.broadcast(p, 0)


def _find_free_port():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.bind(("", 0))
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        return s.getsockname()[1]
    finally:
        s.close()
