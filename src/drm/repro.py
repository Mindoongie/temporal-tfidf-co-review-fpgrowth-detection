"""Tái lập thực nghiệm (TV1 · GĐ3): seed, khóa cache, đồng nhất cấu hình và dấu vết lần chạy.

* `feature_inputs(cfg)`: mọi thứ quyết định bảng đặc trưng B2/B3 ngoài dữ liệu: nội dung các file cấu hình mà
  `configs/pipeline.yaml` trỏ tới (mục `mining` của TV2, cấu hình thời gian của TV4) và mã nguồn các stage.
  Đưa vào khóa cache để sửa code hay cấu hình là tính lại, không lặng lẽ dùng bảng cũ.
* `config_consistency(cfg)`: đối chiếu seed, tần suất snapshot và tỷ lệ chia giữa các file cấu hình của nhóm.
* `provenance(cfg)`: commit git, phiên bản thư viện, băm cấu hình; ghi vào `run_summary.json`.
"""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from pathlib import Path
from typing import Any

import yaml

from .config import PROJECT_ROOT, resolve

# Mã nguồn quyết định bảng đặc trưng B2/B3 (đổi file nào ở đây thì cache cũ không còn hợp lệ)
STAGE_SOURCES = [
    "src/drm/snapshot.py",
    "src/drm/stages/*.py",
    "src/rmd/tv2/*.py",
    "src/text_pipeline/preprocess.py",
    "src/text_pipeline/lsh_similarity.py",
    "src/group-temporal.mjs",
    "src/temporal.mjs",
]

# File cấu hình của nhóm và các khóa cần đồng nhất: (đường dẫn, kiểu, {tên: đường đi trong file})
CONFIG_KEYS = {
    "seed": [
        ("configs/pipeline.yaml", ["seed"]),
        ("configs/default.yaml", ["seed"]),
        ("config/config.yaml", ["random_seed"]),
        ("config/config.yaml", ["model", "lightgbm", "random_state"]),
        ("config/config.yaml", ["model", "logistic_regression", "random_state"]),
        ("config/config_yelpzip.yaml", ["random_seed"]),
        ("configs/text_stage3.json", ["random_state"]),
    ],
    "snapshot_freq": [
        ("configs/pipeline.yaml", ["snapshot_freq"]),
        ("configs/pipeline.yaml", ["stages", "groups", "mining_freq"]),
        ("configs/default.yaml", ["snapshot", "freq"]),
        ("config/config.yaml", ["split", "snapshot_freq"]),
        ("config/config.yaml", ["features", "b1", "snapshot_freq"]),
        ("config/config_yelpzip.yaml", ["split", "snapshot_freq"]),
        ("config/config_yelpzip.yaml", ["features", "b1", "snapshot_freq"]),
        ("configs/text_stage3.json", ["split", "snapshot_freq"]),
    ],
    "split": [
        ("configs/pipeline.yaml", ["split"]),
        ("config/config.yaml", ["split"]),
        ("config/config_yelpzip.yaml", ["split"]),
        ("configs/text_stage3.json", ["split"]),
    ],
}
SPLIT_KEYS = ("train_ratio", "val_ratio", "test_ratio", "align_boundary")


def _read(path: str | Path) -> dict:
    p = resolve(path)
    text = p.read_text(encoding="utf-8-sig")
    return json.loads(text) if p.suffix == ".json" else yaml.safe_load(text)


def _get(d: Any, keys: list[str]) -> Any:
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def file_sha(path: str | Path) -> str:
    """SHA1 của file với xuống dòng chuẩn hóa về LF (Windows checkout CRLF vẫn cho cùng giá trị)."""
    return hashlib.sha1(resolve(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def stage_code_hash(patterns: list[str] = STAGE_SOURCES) -> str:
    h = hashlib.sha1()
    for pat in patterns:
        for p in sorted(PROJECT_ROOT.glob(pat)):
            h.update(p.relative_to(PROJECT_ROOT).as_posix().encode())
            h.update(file_sha(p).encode())
    return h.hexdigest()[:16]


def feature_inputs(cfg: dict) -> dict:
    """Phần cấu hình nằm ngoài pipeline.yaml nhưng ảnh hưởng tới bảng đặc trưng, cộng băm mã nguồn stage."""
    st = cfg["stages"]
    out: dict[str, Any] = {"code": stage_code_hash()}
    if st.get("groups", {}).get("enabled"):
        out["tx_mining"] = _read(st["groups"]["tx_config"]).get("mining")
    if st.get("temporal", {}).get("enabled"):
        out["temporal_cfg"] = _read(st["temporal"]["config"])
    return out


def config_consistency(cfg: dict | None = None) -> dict:
    """Đối chiếu seed / tần suất snapshot / tỷ lệ chia giữa các file cấu hình.

    Trả về {khóa: {"values": [{"file", "key", "value"}], "consistent": bool}}. `cfg` (nếu có) là cấu hình pipeline
    đang chạy, dùng thay cho configs/pipeline.yaml trên đĩa (vd đã sửa bằng tham số dòng lệnh).
    """
    cache: dict[str, dict | None] = {}

    def load(path):
        if path == "configs/pipeline.yaml" and cfg is not None:
            return cfg
        if path not in cache:
            cache[path] = _read(path) if resolve(path).exists() else None
        return cache[path]

    report = {}
    for name, items in CONFIG_KEYS.items():
        vals = []
        for path, keys in items:
            d = load(path)
            if d is None:
                continue
            v = _get(d, keys)
            if v is None:
                continue
            if name == "split":
                v = {k: v.get(k) for k in SPLIT_KEYS}
            vals.append({"file": path, "key": ".".join(keys), "value": v})
        distinct = {json.dumps(x["value"], sort_keys=True) for x in vals}
        report[name] = {"values": vals, "consistent": len(distinct) <= 1}
    return report


def _cmd(args: list[str]) -> str | None:
    try:
        r = subprocess.run(args, cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=20)
        return r.stdout.strip() if r.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def _version(mod: str) -> str | None:
    try:
        return __import__(mod).__version__
    except Exception:
        return None


def provenance(cfg: dict, data_fingerprint: str | None = None) -> dict:
    """Dấu vết một lần chạy: đủ để chạy lại đúng như cũ."""
    files = {"configs/pipeline.yaml", cfg["model"]["params_from"]}
    st = cfg["stages"]
    if st.get("groups", {}).get("enabled"):
        files.add(st["groups"]["tx_config"])
    if st.get("temporal", {}).get("enabled"):
        files.add(st["temporal"]["config"])
    dirty = _cmd(["git", "status", "--porcelain", "--untracked-files=no"])
    return {
        "git_commit": _cmd(["git", "rev-parse", "HEAD"]),
        "git_dirty": bool(dirty) if dirty is not None else None,
        "seed": cfg["seed"],
        "data_fingerprint": data_fingerprint,
        "stage_code_hash": stage_code_hash(),
        "config_sha1": {f: file_sha(f)[:12] for f in sorted(files) if resolve(f).exists()},
        "config_effective": cfg,
        "versions": {"python": platform.python_version(), "node": _cmd(["node", "--version"]),
                     **{m: _version(m) for m in ("numpy", "pandas", "sklearn", "lightgbm", "scipy", "pyarrow")}},
        "platform": platform.platform(),
    }
