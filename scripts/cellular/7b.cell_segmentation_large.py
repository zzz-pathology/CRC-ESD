#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
优化版细胞核分割脚本 —— 处理因超大尺寸导致原流程卡死的 WSI

核心优化：
1. proc_mag=20（利用 OpenSlide level 1 降采样，pred_map mmap 缩小 4 倍）
2. chunk_shape=5000（降低单 chunk 内存峰值）
3. 逐文件独立缓存，完成后立即清理
4. 超时保护：单文件最长 4 小时
5. 优先处理转移组（本批次实际均为非转移组，但逻辑保留）

运行环境: conda bioinfo
"""

import os
import sys
import signal
import shutil
import traceback
import json
import time
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# ── 路径设置 ──
BASE_DIR = "/path/to/ESCA"
SC_MTOP_DIR = f"{BASE_DIR}/1_script/sc_MTOP"
HOVER_DIR = f"{SC_MTOP_DIR}/Hover"
HE_DIR = f"{BASE_DIR}/0_rawData/HE"
METADATA_PATH = f"{BASE_DIR}/0_rawData/metadata.tsv"
OUTPUT_DIR = f"{BASE_DIR}/2_result/7_scMTOP/1_segmentation"
JSON_OUT = f"{OUTPUT_DIR}/json"

os.makedirs(JSON_OUT, exist_ok=True)

# ── 确保 sys.path ──
if HOVER_DIR not in sys.path:
    sys.path.insert(0, HOVER_DIR)
if SC_MTOP_DIR not in sys.path:
    sys.path.insert(0, SC_MTOP_DIR)

# ── 加载元数据 ──
metadata = pd.read_csv(METADATA_PATH, sep='\t', encoding='utf-8')
esd_to_met = dict(zip(metadata['ESD病理号'].astype(str), metadata['metastasis']))
print(f"元数据: {len(metadata)} 患者, 转移 {sum(v=='Yes' for v in esd_to_met.values())} 例")

# ── 找到未完成的文件 ──
he_files = list(Path(HE_DIR).glob("*.tif"))
json_done = {f.stem for f in Path(JSON_OUT).glob("*.json")}
all_stems = {f.stem for f in he_files}
pending_stems = sorted(all_stems - json_done)

# 按转移组优先排序
met_stems = []
nonmet_stems = []
unknown_stems = []
for stem in pending_stems:
    esd_id = stem.split('-')[0]
    met = esd_to_met.get(esd_id, None)
    if met == 'Yes':
        met_stems.append(stem)
    elif met == 'No':
        nonmet_stems.append(stem)
    else:
        unknown_stems.append(stem)

priority_order = met_stems + unknown_stems + nonmet_stems
print(f"\n待处理: {len(pending_stems)} 文件 (转移组 {len(met_stems)}, "
      f"非转移组 {len(nonmet_stems)}, 未知 {len(unknown_stems)})")

if not priority_order:
    print("所有文件已处理完成！")
    sys.exit(0)

# ── 切换到 sc_MTOP 目录 ──
original_cwd = os.getcwd()
os.chdir(SC_MTOP_DIR)

from F1_CellSegment import fun1

os.chdir(original_cwd)


class TimeoutError(Exception):
    pass


def _timeout_handler(signum, frame):
    raise TimeoutError("文件处理超时")


def process_single_wsi(he_file_path, timeout_seconds=14400):
    """
    处理单个 WSI 文件，带超时保护和优化参数。

    优化要点：
    - proc_mag=20: 使用 level 1 (2x downsample)，pred_map 缩小 4 倍
    - chunk_shape=5000: 降低单次 chunk 内存峰值 (原 10000 → 5000)
    - tile_shape=1024: 对应缩小 (原 2048 → 1024)
    """
    he_path = Path(he_file_path)
    stem = he_path.stem
    esd_id = stem.split('-')[0]
    met = esd_to_met.get(esd_id, 'Unknown')

    # 检查文件大小
    size_mb = he_path.stat().st_size / 1024 / 1024
    print(f"\n{'='*60}")
    print(f"处理: {stem}")
    print(f"  大小: {size_mb:.0f} MB, 转移状态: {met}")
    print(f"{'='*60}")

    # 创建临时目录
    temp_input = f"{OUTPUT_DIR}/temp_input/{stem}"
    temp_output = f"{OUTPUT_DIR}/temp_output/{stem}"
    cache_dir = os.path.join(SC_MTOP_DIR, f"cache_large_{stem}")
    os.makedirs(temp_input, exist_ok=True)
    os.makedirs(temp_output, exist_ok=True)
    os.makedirs(cache_dir, exist_ok=True)

    # 清理可能存在的损坏缓存
    for cf in ['pred_map.npy', 'pred_inst.npy', 'cache_chunk.npy', 'src_wsi.npy']:
        fp = os.path.join(cache_dir, cf)
        if os.path.exists(fp):
            try:
                t = np.load(fp, mmap_mode='r')
                del t
            except Exception:
                print(f"  清理损坏缓存: {cf}")
                try:
                    os.remove(fp)
                except Exception:
                    pass

    start_time = time.time()

    try:
        # 设置超时
        signal.signal(signal.SIGALRM, _timeout_handler)
        signal.alarm(timeout_seconds)

        # 复制文件到临时输入目录
        shutil.copy2(str(he_path), f"{temp_input}/{he_path.name}")

        # 保存/设置环境
        current_cwd = os.getcwd()
        original_sys_path = sys.path.copy()

        try:
            if HOVER_DIR not in sys.path:
                sys.path.insert(0, HOVER_DIR)
            if SC_MTOP_DIR not in sys.path:
                sys.path.insert(0, SC_MTOP_DIR)
            os.chdir(SC_MTOP_DIR)

            cache_path_rel = os.path.relpath(cache_dir, SC_MTOP_DIR)

            # ── 核心优化：使用 proc_mag=20 + 更小的 chunk/tile ──
            # 直接调用 InferManager，覆盖默认参数
            import torch
            from Hover.infer.wsi import InferManager

            model_path = 'Hover/hovernet_fast_pannuke_type_tf2pytorch.tar'
            args = {
                'gpu': '0',
                'nr_types': 6,
                'type_info_path': 'Hover/type_info.json',
                'model_mode': 'fast',
                'model_path': model_path,
                'nr_inference_workers': 8,
                'nr_post_proc_workers': 0,
                'batch_size': 16,
            }

            gpu_list = args.pop('gpu')
            os.environ['CUDA_VISIBLE_DEVICES'] = gpu_list
            nr_gpus = torch.cuda.device_count()
            nr_types = int(args['nr_types']) if int(args['nr_types']) > 0 else None

            method_args = {
                'method': {
                    'model_args': {
                        'nr_types': nr_types,
                        'mode': args['model_mode'],
                    },
                    'model_path': args['model_path'],
                },
                'type_info_path': None if args['type_info_path'] == '' else args['type_info_path'],
            }

            run_args = {
                'batch_size': int(args['batch_size']) * nr_gpus,
                'nr_inference_workers': int(args['nr_inference_workers']),
                'nr_post_proc_workers': int(args['nr_post_proc_workers']),
                'patch_input_shape': 256,
                'patch_output_shape': 164,
                'input_dir': os.path.abspath(temp_input),
                'output_dir': os.path.abspath(temp_output),
                'presplit_dir': None,
                'input_mask_dir': '',
                'cache_path': cache_path_rel,
                # ── 关键优化参数 ──
                'proc_mag': 20,          # 原 40 → 20, 利用 level 1
                'ambiguous_size': 64,    # 原 128 → 64
                'chunk_shape': 5000,     # 原 10000 → 5000
                'tile_shape': 1024,      # 原 2048 → 1024
                'save_thumb': True,
                'save_mask': True,
            }

            infer = InferManager(**method_args)
            infer.process_wsi_list(run_args)

        finally:
            os.chdir(current_cwd)
            sys.path[:] = original_sys_path

        # 取消超时
        signal.alarm(0)

        # 移动结果 JSON
        json_file = Path(temp_output) / "json" / f"{stem}.json"
        if json_file.exists():
            final_path = f"{JSON_OUT}/{stem}.json"
            shutil.move(str(json_file), final_path)

            # 验证 JSON
            with open(final_path) as f:
                data = json.load(f)
            n_cells = len(data.get('nuc', {}))
            elapsed = time.time() - start_time
            print(f"  ✓ 完成: {n_cells} 个细胞, 耗时 {elapsed/60:.1f} 分钟")
            return True
        else:
            print(f"  ⚠ 未找到输出 JSON")
            return False

    except TimeoutError:
        signal.alarm(0)
        elapsed = time.time() - start_time
        print(f"  ✗ 超时 ({elapsed/60:.0f} 分钟)")
        return False

    except Exception as e:
        signal.alarm(0)
        elapsed = time.time() - start_time
        print(f"  ✗ 错误 ({elapsed/60:.1f} min): {e}")
        traceback.print_exc()
        return False

    finally:
        # 清理临时文件和缓存
        shutil.rmtree(temp_input, ignore_errors=True)
        shutil.rmtree(temp_output, ignore_errors=True)
        shutil.rmtree(cache_dir, ignore_errors=True)


# ── 主循环 ──
results = {'success': [], 'failed': [], 'timeout': []}
for stem in tqdm(priority_order, desc="处理进度"):
    he_path = Path(HE_DIR) / f"{stem}.tif"
    if not he_path.exists():
        print(f"  跳过（文件不存在）: {stem}")
        continue

    ok = process_single_wsi(str(he_path))
    if ok:
        results['success'].append(stem)
    else:
        results['failed'].append(stem)

# ── 汇总 ──
print(f"\n{'='*60}")
print(f"处理完成汇总:")
print(f"  成功: {len(results['success'])}")
print(f"  失败: {len(results['failed'])}")
if results['success']:
    print(f"  成功文件: {results['success']}")
if results['failed']:
    print(f"  失败文件: {results['failed']}")
print(f"{'='*60}")
