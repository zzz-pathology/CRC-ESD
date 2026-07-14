#!/usr/bin/env python
# coding: utf-8
"""
sc-MTOP × scanpy 单细胞分析 —— 全局池化 1% 下采样版本

与原版 10.scanpy_analysis.py 的区别：
- 原版：每张切片各取 5%（per-slide ratio）
- 本版：所有切片所有细胞 pool 在一起，全局随机取 1%
  实现上对每张切片做 Bernoulli(p=0.01) 采样，统计上等价于全局
  无放回抽 N/100；切片间不归一，切片越大贡献越多细胞。

输入：2_result/7_scMTOP/2_features/<sample>/<sample>_Feats_{T,I,S}.csv
输出：2_result/7_scMTOP/4_scanpy_analysis_1pct/{adata,figures,tables}

环境：conda activate bioinfo
"""

import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

import scanpy as sc
import anndata as ad

warnings.filterwarnings('ignore')

# ── 路径 ──
BASE_DIR = os.environ.get("ESCA_BASE", "/path/to/ESCA")
METADATA_PATH = f"{BASE_DIR}/0_rawData/metadata.tsv"
FEATURE_DIR = f"{BASE_DIR}/2_result/7_scMTOP/2_features"
OUT_DIR = f"{BASE_DIR}/2_result/7_scMTOP/4_scanpy_analysis_1pct"

for sub in ("adata", "figures", "tables"):
    os.makedirs(f"{OUT_DIR}/{sub}", exist_ok=True)

# ── scanpy 设置 ──
sc.settings.verbosity = 3
sc.settings.figdir = f"{OUT_DIR}/figures"
sc.settings.set_figure_params(dpi=80, facecolor='white')

# ── 重复性 ──
SEED = 42
SAMPLE_RATIO = 0.01
np.random.seed(SEED)

# ── metadata ──
metadata = pd.read_csv(METADATA_PATH, sep='\t', encoding='utf-8')
print(f"metadata: {len(metadata)} 患者")


def match_sample_to_patient(sample_name, metadata):
    """根据 sample 文件名匹配 metadata 行"""
    for col in ['ESD病理号', '病理号', '病案号']:
        if col not in metadata.columns:
            continue
        for v in metadata[col].astype(str):
            if v and v in sample_name:
                row = metadata[metadata[col].astype(str) == v].iloc[0]
                metas = str(row.get('metastasis', ''))
                return {
                    'patient_id': str(row.get('ESD病理号', sample_name)),
                    'pathology_id': str(row.get('病理号', '')),
                    'case_id': str(row.get('病案号', '')),
                    'gender': str(row.get('性别', '')),
                    'age': row.get('年龄', np.nan),
                    'stage': str(row.get('stage', '')),
                    'metastasis': metas,
                    'metastasis_binary': int(metas == 'Yes'),
                }
    return {
        'patient_id': sample_name, 'pathology_id': '', 'case_id': '',
        'gender': '', 'age': np.nan, 'stage': '',
        'metastasis': '', 'metastasis_binary': -1,
    }


def parse_centroid(s):
    try:
        x, y = [float(t.strip()) for t in s.strip('[]').split(',')]
        return x, y
    except Exception:
        return np.nan, np.nan


def stream_sample_cells(feature_dir, cell_type='T', sample_ratio=0.01):
    """
    流式 Bernoulli 抽样：对每张切片读完特征后立即按 p=sample_ratio 采样，
    统计上等价于全局池化无放回 1% 抽样，但峰值内存只有最终结果的大小。
    """
    feature_base = Path(feature_dir)
    sample_dirs = sorted([d for d in feature_base.iterdir() if d.is_dir()])
    print(f"  {cell_type} 候选样本目录: {len(sample_dirs)}")

    all_X, all_obs = [], []
    feature_cols = None
    total_raw, total_kept = 0, 0
    rng_master = np.random.default_rng(SEED + hash(cell_type) % 10000)

    for sd in tqdm(sample_dirs, desc=f"  load+sample {cell_type}"):
        sample_name = sd.name
        feat_file = sd / f"{sample_name}_Feats_{cell_type}.csv"
        if not feat_file.exists():
            alt = list(sd.glob(f"*_Feats_{cell_type}.csv"))
            if not alt:
                continue
            feat_file = alt[0]
        try:
            df = pd.read_csv(feat_file)
        except Exception as e:
            print(f"    ⚠️ {sample_name} 读取失败: {e}")
            continue
        if len(df) == 0:
            continue
        total_raw += len(df)

        # 每张切片用独立 rng（保证 sample_ratio 是真正的伯努利，统计上等价于全局池化）
        rng = np.random.default_rng(rng_master.integers(0, 2**31 - 1))
        keep_mask = rng.random(len(df)) < sample_ratio
        if keep_mask.sum() == 0:
            continue
        df_s = df.iloc[keep_mask].copy()
        total_kept += len(df_s)

        exclude = {'name', 'Bbox', 'Centroid', 'Contour', 'CellType'}
        if cell_type != 'I':
            exclude.add('stromaBlocker')
        cols = [c for c in df_s.columns if c not in exclude]
        if feature_cols is None:
            feature_cols = cols
        else:
            # 取交集以兼容缺列样本
            feature_cols = [c for c in feature_cols if c in cols]

        X = df_s[feature_cols].values.astype(np.float32)
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

        cents = df_s['Centroid'].apply(parse_centroid)
        pinfo = match_sample_to_patient(sample_name, metadata)
        n = len(df_s)
        obs = pd.DataFrame({
            'sample_name': [sample_name] * n,
            'cell_id': df_s['name'].values if 'name' in df_s.columns else [f"{sample_name}_c{i}" for i in range(n)],
            'x_coord': [c[0] for c in cents],
            'y_coord': [c[1] for c in cents],
            'patient_id': [pinfo['patient_id']] * n,
            'pathology_id': [pinfo['pathology_id']] * n,
            'case_id': [pinfo['case_id']] * n,
            'gender': [pinfo['gender']] * n,
            'age': [pinfo['age']] * n,
            'stage': [pinfo['stage']] * n,
            'metastasis': [pinfo['metastasis']] * n,
            'metastasis_binary': [pinfo['metastasis_binary']] * n,
        })

        all_X.append(X)
        all_obs.append(obs)

    if not all_X or feature_cols is None:
        print(f"  ❌ 没有 {cell_type} 数据")
        return None

    # 极少数样本可能缺列：按位置截断到最终 feature_cols 数量
    n_feat = len(feature_cols)
    aligned = [X_i[:, :n_feat] if X_i.shape[1] != n_feat else X_i for X_i in all_X]
    X_all = np.vstack(aligned)
    obs_all = pd.concat(all_obs, ignore_index=True)
    print(f"  {cell_type} 总细胞 {total_raw:,} → 保留 {total_kept:,} ({total_kept/max(total_raw,1)*100:.3f}%)")
    print(f"  特征维度: {X_all.shape[1]}")

    adata = ad.AnnData(X=X_all, obs=obs_all)
    adata.var_names = list(feature_cols)
    # 把空间坐标也存到 obsm 方便后续可视化
    adata.obsm['spatial'] = obs_all[['x_coord', 'y_coord']].to_numpy(dtype=np.float32)
    return adata


def run_scanpy(adata, name):
    """标准 scanpy 流程：normalize → log → scale → PCA → neighbors → leiden → UMAP"""
    if adata is None or adata.n_obs == 0:
        print(f"⚠️ {name}: empty, skip")
        return None

    print(f"\n{'=' * 60}\n{name}: scanpy 流程  shape={adata.shape}\n{'=' * 60}")

    sc.pp.normalize_total(adata, inplace=True)
    sc.pp.log1p(adata)
    sc.pp.scale(adata, max_value=10)

    # 防御性 nan 处理
    n_nan = np.isnan(adata.X).sum()
    n_inf = np.isinf(adata.X).sum()
    if n_nan or n_inf:
        print(f"  清理 {n_nan} NaN / {n_inf} Inf")
        adata.X = np.nan_to_num(adata.X, nan=0.0, posinf=0.0, neginf=0.0)

    n_comps = min(50, adata.n_vars - 1, adata.n_obs - 1)
    sc.tl.pca(adata, svd_solver='arpack', n_comps=n_comps)
    sc.pl.pca_variance_ratio(adata, n_pcs=n_comps, show=False,
                             save=f'_{name}_pca_variance.pdf')

    sc.pp.neighbors(adata, n_neighbors=15, n_pcs=min(30, n_comps))
    sc.tl.leiden(adata, resolution=0.5, random_state=SEED)
    sc.tl.umap(adata, random_state=SEED)

    print(f"  leiden clusters: {adata.obs['leiden'].nunique()}")

    sc.pl.umap(adata, color='leiden', legend_loc='on data', show=False,
               save=f'_{name}_leiden.pdf', title=f'{name} leiden')
    if 'metastasis' in adata.obs.columns:
        sc.pl.umap(adata, color='metastasis', show=False,
                   save=f'_{name}_metastasis.pdf', title=f'{name} metastasis')

    # 簇统计
    cluster_stats = (
        adata.obs.groupby('leiden')
        .agg(n_cells=('leiden', 'size'),
             n_samples=('sample_name', 'nunique'),
             metastasis_rate=('metastasis_binary',
                              lambda s: (s == 1).mean() if (s != -1).any() else np.nan))
        .reset_index()
    )
    cluster_stats.to_csv(f"{OUT_DIR}/tables/{name}_leiden_summary.csv", index=False)

    adata.write(f"{OUT_DIR}/adata/adata_{name}.h5ad")
    print(f"  → {OUT_DIR}/adata/adata_{name}.h5ad")
    return adata


def main():
    print("\n========== 1% 全局池化抽样 ==========\n")
    for cell_type, label in [('T', 'tumor'), ('I', 'inflam'), ('S', 'stroma')]:
        adata = stream_sample_cells(FEATURE_DIR, cell_type=cell_type,
                                    sample_ratio=SAMPLE_RATIO)
        run_scanpy(adata, label)

    print("\n========== 完成 ==========")
    print(f"输出目录: {OUT_DIR}")


if __name__ == "__main__":
    main()
