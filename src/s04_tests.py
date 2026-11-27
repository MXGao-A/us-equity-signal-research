"""
第 4 步：逐个检验信号。
时间分三段：设计期 1990-1999 | 样本外 2000-2021 | 留出期 2022-2025（本脚本不看留出期，除非 HOLDOUT=1）
指标：
  IC      每月信号排名与下月收益排名的相关系数（Spearman）
  t       IC 均值的 t 统计量（Newey-West，3 阶滞后）
  多空    信号最高 20% 减最低 20%，等权，年化
"""
import pandas as pd, numpy as np, json, sys, os
from lib import *
HOLDOUT = os.environ.get('HOLDOUT') == '1'
LOG = []
def log(*a):
    s = ' '.join(str(x) for x in a); print(s); LOG.append(s)

u = pd.read_parquet('out/sig.parquet')
CATS = json.load(open('out/cats.json'))
SIGS = [s for v in CATS.values() for s in v] + ['rev1']
u = u.dropna(subset=['ret_fwd'])
if not HOLDOUT:
    u = u[u['date'] <= '2021-12-31']
PER = {'设计期90-99': ('1990-01-01', '1999-12-31'), '样本外00-21': ('2000-01-01', '2021-12-31')}
if HOLDOUT: PER['留出期22-25'] = ('2022-01-01', '2025-12-31')

def nw_t(x, L=3):
    x = np.asarray(x, float); x = x[~np.isnan(x)]; n = len(x)
    if n < 12: return np.nan
    e = x - x.mean(); v = (e @ e) / n
    for k in range(1, L + 1):
        v += 2 * (1 - k / (L + 1)) * (e[k:] @ e[:-k]) / n
    return x.mean() / np.sqrt(v / n)

u['rr'] = u.groupby('date')['ret_fwd'].rank()
def ic_series(col):
    return rank_ic(u, col)

def ls_series(col, q=0.2):
    pct = u.groupby('date')[col].rank(pct=True)
    top = u[pct > 1 - q].groupby('date')['ret_fwd'].mean()
    bot = u[pct <= q].groupby('date')['ret_fwd'].mean()
    return top - bot

rows, ICS, LSS = [], {}, {}
cols = [('n_' + s, s) for s in SIGS] + [('n_' + c, '【' + c + '】') for c in CATS]
for col, name in cols:
    ic = ic_series(col); ls = ls_series(col)
    ICS[name] = ic; LSS[name] = ls
    icz = ic_series('z_' + col[2:])                         # 不做行业调整的版本，作参照
    r = {'信号': name}
    for pn, (a, b) in PER.items():
        x, l = ic.loc[a:b], ls.loc[a:b]
        r[pn + ' IC'] = x.mean(); r[pn + ' t'] = nw_t(x); r[pn + ' IC>0'] = (x > 0).mean()
        r[pn + ' 多空年化'] = l.mean() * 12; r[pn + ' 多空夏普'] = l.mean() / l.std() * np.sqrt(12)
        r[pn + ' IC(未行业调整)'] = icz.loc[a:b].mean()
    rows.append(r)
T = pd.DataFrame(rows).set_index('信号')
pd.set_option('display.width', 300, 'display.max_columns', 40)
for pn in PER:
    log(f'\n===== {pn} =====')
    sub = T[[c for c in T.columns if c.startswith(pn)]].copy(); sub.columns = [c.replace(pn + ' ', '') for c in sub.columns]
    log(sub.round(3).to_string())

# 多一个月滞后：如果某信号的 IC 在多滞后一个月后大幅下降，要怀疑是否用到了未来信息
log('\n===== 额外滞后一个月的 IC（样本外 2000-2021）=====')
v = u[['permno', 'date'] + ['n_' + s for s in SIGS]].copy(); v['date'] = v['date'] + pd.offsets.MonthEnd(1)
v.columns = ['permno', 'date'] + ['L_' + s for s in SIGS]
u = u.merge(v, on=['permno', 'date'], how='left')
lag_rows = []
for s in SIGS:
    a, b = PER['样本外00-21']
    lag_rows.append({'信号': s, '正常': ICS[s].loc[a:b].mean(), '多滞后一月': ic_series('L_' + s).loc[a:b].mean()})
log(pd.DataFrame(lag_rows).set_index('信号').round(4).T.to_string())

# 类别之间的相关性（多空收益）
log('\n===== 五类信号多空收益的相关性（样本外）=====')
C = pd.DataFrame({c: LSS['【' + c + '】'] for c in CATS}).loc['2000-01-01':'2021-12-31']
log(C.corr().round(2).to_string())

tag = 'holdout' if HOLDOUT else 'dev'
T.to_csv(f'out/signal_tests_{tag}.csv'); pd.DataFrame(ICS).to_csv(f'out/ic_series_{tag}.csv'); pd.DataFrame(LSS).to_csv(f'out/ls_series_{tag}.csv')
open(f'out/log_04_{tag}.txt', 'w').write('\n'.join(LOG))
