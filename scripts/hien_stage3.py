"""TV4 stage 3: validation ablations and process-tree RSS on real YelpZip."""
import argparse
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import _bootstrap
import numpy as np
import pandas as pd
import psutil
import yaml
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score

from drm.stages.groups import MiningConfig, mine_group_versions
from drm.stages.group_features import group_features
from drm.stages.temporal_bridge import temporal_group_features
from rmd.tv2.pairs import pair_features
import sys
sys.path.insert(0, str(_bootstrap.ROOT))
from src.features.b1_features import B1FeatureExtractor
from src.models.baseline import train_baseline, predict_baseline

ROOT = _bootstrap.ROOT
OUT = ROOT / 'reports/hien_stage3'


@contextmanager
def measure(name, n, results):
    process = psutil.Process()
    stop = threading.Event()
    def rss():
        total = 0
        for p in [process, *process.children(recursive=True)]:
            try:
                total += p.memory_info().rss
            except psutil.NoSuchProcess:
                pass
        return total / 2**20
    peak = [rss()]
    def monitor():
        while not stop.wait(.1):
            peak[0] = max(peak[0], rss())
    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()
    start = time.perf_counter()
    try:
        yield
    finally:
        stop.set()
        thread.join()
        results.append(dict(rows=n, stage=name, seconds=time.perf_counter()-start,
                            peak_rss_mib=max(peak[0], rss())))
        print(name, results[-1], flush=True)


def run(fraction, dataset='yelpzip'):
    cfg = yaml.safe_load((ROOT/'configs/pipeline.yaml').read_text(encoding='utf8'))
    tv5 = yaml.safe_load((ROOT/cfg['model']['params_from']).read_text(encoding='utf8'))
    path = ROOT/'data/interim'/dataset/'reviews.parquet'
    large_profile = dataset != 'yelpzip'
    if large_profile:
        from src.temporal_split import temporal_train_val_test_split
        dates = pd.read_parquet(path, columns=['review_id', 'timestamp'])
        tr, va, _, _ = temporal_train_val_test_split(
            dates, **cfg['split'], snapshot_freq=cfg['snapshot_freq'])
        split = pd.concat([tr.assign(split='train'), va.assign(split='val')])
    else:
        split = pd.read_csv(ROOT/'outputs/hien_real/split_assignments.csv')
    dev = split[split.split.isin(['train','val'])].sort_values(['timestamp','review_id'])
    limit = dev.iloc[max(0,int(len(dev)*fraction)-1)].snapshot_cutoff
    dev = dev[dev.snapshot_cutoff <= limit]
    ids = set(dev.review_id)
    n = len(ids)
    costs = []
    with measure('read', n, costs):
        raw = pd.read_parquet(path, filters=[('timestamp','<=',pd.Timestamp(dev.timestamp.max()))])
        assert set(raw.review_id) == ids and raw.review_id.is_unique
        raw = raw.sort_values(['timestamp','review_id']).reset_index(drop=True)
    data = raw.drop(columns=['label','label_raw'])
    with measure('pairs', n, costs):
        pair = pair_features(data, 'W')
    group_cfg = cfg['stages']['groups']
    tx = yaml.safe_load((ROOT/group_cfg['tx_config']).read_text(encoding='utf8'))['mining']
    with measure('closed_itemsets', n, costs):
        versions = mine_group_versions(data, MiningConfig(tx=tx, **{k:v for k,v in group_cfg.items() if k not in ['enabled','tx_config']}))
    with measure('group_and_GCS', n, costs):
        group = group_features(data, versions, 'W')
    with measure('temporal', n, costs):
        temporal = temporal_group_features(data, versions, yaml.safe_load((ROOT/cfg['stages']['temporal']['config']).read_text()), weekly=True)
    # Full run uses the official split. Smaller prefixes benchmark training only.
    train_ids = set(dev.loc[dev.split=='train','review_id'])
    train = raw[raw.review_id.isin(train_ids)].copy()
    val = raw[~raw.review_id.isin(train_ids)].copy()
    for part in (train,val):
        part['text'] = part.text.fillna('').astype(object)
        part['rating'] = part.rating.astype(float)
    full = fraction == 1
    with measure('B1_features', n, costs):
        opts = tv5['features']['b1'].copy()
        opts['tfidf_ngram_range'] = tuple(opts['tfidf_ngram_range'])
        ext = B1FeatureExtractor(**opts)
        base = ext.fit_transform(train).reset_index(drop=True)
        if full:
            base = pd.concat([base,ext.transform(val,history_df=train)],ignore_index=True)
    ordered = pd.concat([train,val] if full else [train]).review_id
    extra = pd.concat([x.set_index('review_id').loc[ordered].reset_index(drop=True) for x in [pair,group,temporal]],axis=1)
    base = base.astype(np.float32)
    del raw, data, ext, versions, group, temporal, pair
    blocks = {'pair':'pair_', 'group':'fpg_', 'text':'gcs_', 'time':'tmp_'}
    cases = {'B3':list(blocks)}
    if full and not large_profile:
        cases.update({'B1':[]})
        for key in blocks:
            cases['only_'+key] = [key]
            cases['without_'+key] = [k for k in blocks if k!=key]
    scores = []
    baseline_predictions = {}
    for name, keys in cases.items():
        cols = [c for k in keys for c in extra if c.startswith(blocks[k])]
        X = pd.concat([base,extra[cols]],axis=1)
        with measure('train_'+name,n,costs):
            model = train_baseline(X.iloc[:len(train)],train.label.to_numpy(dtype=int),
                model_type='lightgbm',model_params={**tv5['model']['lightgbm'],'n_jobs':4})
        if full and not large_profile:
            y = val.label.to_numpy(dtype=int)
            pred = predict_baseline(model,X.iloc[len(train):])
            if name in ('B1','B3') or name.startswith('only_'):
                baseline_predictions[name] = pred
            scores.append(dict(model=name,columns=X.shape[1],train=len(train),validation=len(val),
                               AP=average_precision_score(y,pred),AUC=roc_auc_score(y,pred),
                               F1_at_05=f1_score(y,pred >= .5),
                               precision_at_100=y[np.argsort(-pred,kind='stable')[:100]].mean()))
            pd.DataFrame(scores).to_csv(ROOT/'outputs/gd3_partial.csv',index=False)
        del X, model
    OUT.mkdir(parents=True,exist_ok=True)
    profile = f'profile_{dataset}_{fraction}.csv' if large_profile else f'profile_{fraction}.csv'
    pd.DataFrame(costs).to_csv(OUT/profile,index=False)
    if full and not large_profile:
        pd.DataFrame(scores).to_csv(OUT/'ablation.csv',index=False)
        # Fixed weight chosen before scoring. Keep this candidate distinct from B3.
        blend = (baseline_predictions['B1'] + baseline_predictions['B3']) / 2
        # Each single-block model includes the same B1 features. Give each block one vote.
        block_blend = np.mean([baseline_predictions['only_' + key] for key in blocks], axis=0)
        candidates = {'B1_B3_equal_weight': blend, 'four_block_equal_weight': block_blend}
        pd.DataFrame([dict(candidate=name, AP=average_precision_score(y, probabilities),
                           AUC=roc_auc_score(y, probabilities), validation=len(y))
                      for name, probabilities in candidates.items()]).to_csv(
            OUT/'blend_validation.csv', index=False)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--fraction',type=float,choices=[.1,.3,1.],default=1.)
    p.add_argument('--dataset', choices=['yelpzip', 'yelpzip_nonnyc', 'yelpnyc', 'yelpzip_full'],
                   default='yelpzip')
    args = p.parse_args()
    run(args.fraction, args.dataset)




