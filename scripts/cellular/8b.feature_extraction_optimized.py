#!/usr/bin/env python
# coding: utf-8
"""
sc-MTOP 特征提取 —— 优化版续跑脚本

针对大型 WSI（百万级细胞）效率低的问题做了以下优化（见 sc_MTOP/WSIGraph.py）：
1. multiprocessing 由 spawn 改 fork —— worker 即时启动、无重复 import，
   并根治原 spawn 下子进程重入主模块导致的 fork-bomb
2. GLCM 改为 2048×2048 空间网格 tile-cache —— WSI 随机读次数从 N 降到 ~几百
3. 图中心性 getGraphCenterFeatures 改为子图级并行 —— 上万连通分量跨核并行，
   原实现是串行遍历（百万级切片的主要瓶颈）
4. 超大连通分量（>10万节点）的 betweenness/closeness 用 cutoff 近似保证可计算
5. 内部并行度由 SCMTOP_NPROC 控制（默认 20）

正确性已验证：小样本输出与原版逐列 0 误差。

特性：
- 跳过已完成样本（4 个特征文件齐全）
- 按细胞数升序处理（先跑快的小样本，尽早产出）
- 每个样本独立子进程 + 超时保护，单样本卡死不影响整体
- 串行处理（一次一个样本，每个用 SCMTOP_NPROC 核），内存可控

环境：conda activate bioinfo
用法：python 8b.feature_extraction_optimized.py
"""

import os
import sys
import time
import subprocess
from pathlib import Path

BASE_DIR = os.environ.get("ESCA_BASE", "/path/to/ESCA")
SC_MTOP_DIR = f"{BASE_DIR}/1_script/sc_MTOP"
HE_DIR = f"{BASE_DIR}/0_rawData/HE"
SEG_DIR = f"{BASE_DIR}/2_result/7_scMTOP/1_segmentation/json"
OUT_DIR = f"{BASE_DIR}/2_result/7_scMTOP/2_features"
LOG_DIR = f"{BASE_DIR}/2_result/7_scMTOP/logs"

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

NPROC = int(os.environ.get("SCMTOP_NPROC", "20"))

# 每样本超时（秒），按细胞数分级
def timeout_for(n_cells):
    if n_cells < 300_000:
        return 30 * 60       # 30 min
    if n_cells < 800_000:
        return 90 * 60       # 1.5 h
    if n_cells < 1_500_000:
        return 180 * 60      # 3 h
    return 300 * 60          # 5 h（>1.5M 超大样本）


def is_done(sample):
    d = Path(OUT_DIR) / sample
    if not d.exists():
        return False
    need = [d / f"{sample}_Feats_{t}.csv" for t in 'TIS'] + [d / f"{sample}_Edges.csv"]
    return all(f.exists() and f.stat().st_size > 0 for f in need)


def find_wsi(sample):
    cands = list(Path(HE_DIR).glob(f"{sample}*"))
    return str(cands[0]) if cands else None


# 单样本 worker 脚本（独立子进程执行，便于超时 kill）
WORKER_SRC = '''
import os, sys, time
sys.path.insert(0, "{sc_mtop}")
from F3_FeatureExtract import fun3
js, wsi, out = sys.argv[1], sys.argv[2], sys.argv[3]
t0 = time.time()
fun3(json_path=js, wsi_path=wsi, output_path=out, xml_path=None)
print(f"__FUN3_DONE__ {{time.time()-t0:.1f}}s", flush=True)
'''


def main():
    worker_py = "/tmp/_scmtop_worker.py"
    with open(worker_py, "w") as f:
        f.write(WORKER_SRC.format(sc_mtop=SC_MTOP_DIR))

    json_files = sorted(Path(SEG_DIR).glob("*.json"))
    print(f"分割结果总数: {len(json_files)}")

    # 统计 + 排序（按细胞数升序，小样本先跑）
    # 用 JSON 文件大小估算细胞数（实测 ~1240 cells/MB，强线性），
    # 避免 json.load 163 个巨型文件（会耗 30+ 分钟，且 fun3 内还要再读一次）
    CELLS_PER_MB = 1240
    todo = []
    for jf in json_files:
        sample = jf.stem
        if is_done(sample):
            continue
        if find_wsi(sample) is None:
            print(f"⚠️ 跳过 {sample}: 找不到 WSI")
            continue
        n = int(jf.stat().st_size / 1e6 * CELLS_PER_MB)
        todo.append((n, sample, str(jf)))
    todo.sort()

    done_cnt = len(json_files) - len(todo)
    print(f"已完成: {done_cnt} | 待处理: {len(todo)}")
    print(f"内部并行度 SCMTOP_NPROC={NPROC}")
    if todo:
        print(f"细胞数范围: {todo[0][0]:,} ~ {todo[-1][0]:,}")

    ok, fail = [], []
    t_all = time.time()
    for i, (n_cells, sample, jf) in enumerate(todo, 1):
        wsi = find_wsi(sample)
        if wsi is None:
            fail.append((sample, "WSI 丢失"))
            continue
        tmo = timeout_for(n_cells)
        print(f"\n[{i}/{len(todo)}] {sample}  ({n_cells:,} cells, timeout {tmo//60}min)",
              flush=True)
        env = dict(os.environ)
        env["SCMTOP_NPROC"] = str(NPROC)
        t0 = time.time()
        try:
            r = subprocess.run(
                [sys.executable, "-u", worker_py, jf, wsi, OUT_DIR],
                env=env, timeout=tmo,
                stdout=subprocess.DEVNULL,  # fun3 日志噪声大，丢弃；只看结果
                stderr=subprocess.PIPE,
            )
            dt = time.time() - t0
            if is_done(sample):
                ok.append(sample)
                print(f"  ✓ 完成 ({dt:.0f}s)", flush=True)
            else:
                fail.append((sample, f"未生成完整输出 rc={r.returncode}"))
                err = r.stderr.decode(errors='ignore')[-500:] if r.stderr else ''
                print(f"  ✗ 失败 ({dt:.0f}s) rc={r.returncode}\n  stderr尾: {err}",
                      flush=True)
        except subprocess.TimeoutExpired:
            fail.append((sample, f"timeout {tmo}s"))
            print(f"  ⏱️ 超时 {tmo//60}min，跳过", flush=True)
        except Exception as e:
            fail.append((sample, repr(e)))
            print(f"  ✗ 异常: {e}", flush=True)

        el = time.time() - t_all
        print(f"  进度: {len(ok)} 成功 / {len(fail)} 失败 / 剩 {len(todo)-i} "
              f"| 已用 {el/3600:.1f}h", flush=True)

    print(f"\n{'='*50}\n全部结束: {len(ok)} 成功, {len(fail)} 失败")
    if fail:
        print("失败列表:")
        for s, why in fail:
            print(f"  {s}: {why}")


if __name__ == "__main__":
    main()
