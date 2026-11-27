"""
第 7 步：稳健性检验 + 行业视角。
  A. "精选100" 的参数换一换，结论还在不在（只在 2021 年及以前的数据上看）
  B. 逐年超额收益
  C. 行业层面：把个股总分按行业组汇总，每月选 5 个行业组
"""
import pandas as pd, numpy as np, json, os
from lib import *
HOLDOUT = os.environ.get('HOLDOUT') == '1'
END = '2025-12-31' if HOLDOUT else '2021-12-31'
LOG = []
def log(*a):
    s = ' '.join(str(x) for x in a); print(s); LOG.append(s)
pd.set_option('display.width', 320, 'display.max_columns', 40)

u = pd.read_parquet('out/sig.parquet')
ff = pd.read_parquet('out/ff.parquet').set_index('date')
CATS = list(json.load(open('out/cats.json')).keys())
u = u[(u['date'] <= END) & (u['date'] < '2025-12-31')].copy()
u['r'] = u['ret_fwd'].fillna(0.0)
std = lambda s: s / s.groupby(u['date']).transform('std')
u['score_eq'] = std(u[['n_' + c for c in CATS]].mean(axis=1))
u['score_raw'] = std(u[['z_' + c for c in CATS]].mean(axis=1))              # 不做行业调整
for c in CATS:
    u['loo_' + c] = std(u[['n_' + k for k in CATS if k != c]].mean(axis=1))  # 去掉某一类
u['score_rand'] = np.random.default_rng(1).normal(size=len(u))              # 随机选股对照

run = make_engine(u)
B = run(w_bench, 0)['net']; EW = run(w_equal)['net']
OOS = ('2000-01-01', '2021-12-31')
def line(o, a, b, bench=B):
    act = (o['net'] - bench).loc[a:b]
    return {'超额(年化)%': act.mean() * 12 * 100, '跟踪误差%': act.std() * np.sqrt(12) * 100,
            '信息比率': act.mean() / act.std() * np.sqrt(12), '年换手(单边)': o['trade'].loc[a:b].mean() * 6}

# ------------------------------------------------------------ A. 参数敏感性
log('===== A. 参数敏感性：样本外 2000-2021，对比市值加权基准 =====')
rows = {}
base = run(mk_top('score_eq')); rows['基准设定: 100只/缓冲200/板块上限25'] = line(base, *OOS)
for n in [30, 50, 200]:
    rows[f'持股 {n} 只'] = line(run(mk_top('score_eq', n=n, buf=2 * n, sec_cap=max(n // 4, 8))), *OOS)
rows['不设缓冲'] = line(run(mk_top('score_eq', buf=100)), *OOS)
rows['缓冲 300'] = line(run(mk_top('score_eq', buf=300)), *OOS)
rows['不限板块'] = line(run(mk_top('score_eq', sec_cap=100)), *OOS)
rows['总分不做行业调整'] = line(run(mk_top('score_raw')), *OOS)
for c in CATS:
    rows[f'去掉 {c} 类'] = line(run(mk_top('loo_' + c)), *OOS)
rows['随机选 100 只(对照)'] = line(run(mk_top('score_rand')), *OOS)
A = pd.DataFrame(rows).T
log(A.round(2).to_string())
log('\n同样的组合，改为对比"等权股票池"（扣掉了"等权相对市值加权"本身的差别）:')
log(pd.DataFrame({'精选100': line(base, *OOS, bench=EW), '随机100': line(run(mk_top('score_rand')), *OOS, bench=EW)}).T.round(2).to_string())
log('\n分两段:')
log(pd.DataFrame({'2000-2010': line(base, '2000-01-01', '2010-12-31'), '2011-2021': line(base, '2011-01-01', '2021-12-31')}).T.round(2).to_string())
A.to_csv('out/robust_params.csv')

# ------------------------------------------------------------ B. 逐年
act = (base['net'] - B)
yr = pd.DataFrame({'精选100': (1 + base['net']).groupby(base.index.year).prod() - 1,
                   '基准': (1 + B).groupby(B.index.year).prod() - 1})
yr['超额'] = yr['精选100'] - yr['基准']
yr = yr[yr.index <= int(END[:4])]
log('\n===== B. 逐年收益 (%) ====='); log((yr * 100).round(1).T.to_string())
log(f'跑赢年份: {(yr["超额"] > 0).sum()} / {len(yr)}')
yr.to_csv('out/yearly.csv')

# ------------------------------------------------------------ C. 行业视角
log('\n===== C. 行业组轮动 =====')
u['w'] = u['mktcap']
uu = u[u['ggroup'] != '0000'].copy(); uu['ret0'] = uu['ret'].fillna(0)
kk = ['date', 'ggroup']
G = pd.DataFrame({'n': uu.groupby(kk).size(), 'cap': uu.groupby(kk)['mktcap'].sum(),
                  'score': wavg(uu, 'score_eq', 'w', kk), 'r': wavg(uu, 'r', 'w', kk), 'ret': wavg(uu, 'ret0', 'w', kk)}).reset_index()
G = G[G['n'] >= 5]
Rg = G.pivot(index='date', columns='ggroup', values='ret')
momg = np.expm1(np.log1p(Rg).shift(1).rolling(11, min_periods=11).sum())      # 行业组自身的 12-1 动量
G = G.merge(momg.stack().rename('gmom').reset_index(), on=['date', 'ggroup'], how='left')
def grp_ic(col):
    d = G.dropna(subset=[col])
    return grp_corr(d.groupby('date')[col].rank(), d.groupby('date')['r'].rank(), d['date'])
def grp_top(col, k=5):
    d = G.dropna(subset=[col]).copy(); d['rk'] = d.groupby('date')[col].rank(ascending=False)
    x = d[d['rk'] <= k].groupby('date')['r'].mean(); x.index = x.index + pd.offsets.MonthEnd(1); return x
allg = G.groupby('date')['r'].mean(); allg.index = allg.index + pd.offsets.MonthEnd(1)
PER = {'设计期 90-99': ('1990-02-01', '1999-12-31'), '样本外 00-21': OOS}
if HOLDOUT: PER['留出期 22-25'] = ('2022-01-01', '2025-12-31')
log(f'行业组数量(每月平均): {G.groupby("date").size().mean():.1f}')
rows = {}
for pn, (a, b) in PER.items():
    for name, col in [('个股总分汇总', 'score'), ('行业动量(对照)', 'gmom')]:
        ic = grp_ic(col).loc[a:b]; top = grp_top(col).loc[a:b]
        exb = (top - B).loc[a:b].dropna(); exa = (top - allg).loc[a:b].dropna()
        rows[(pn, name)] = {'行业层面IC': ic.mean(), 'IC t值': ic.mean() / ic.std() * np.sqrt(len(ic)),
                            '前5行业超额(对基准)%': exb.mean() * 12 * 100, '信息比率': exb.mean() / exb.std() * np.sqrt(12),
                            '前5行业超额(对行业等权)%': exa.mean() * 12 * 100}
log(pd.DataFrame(rows).T.round(3).to_string())
G.to_csv('out/industry_groups.csv', index=False)

if HOLDOUT:
    d = G.copy(); d['rk_score'] = d.groupby('date')['score'].rank(ascending=False); d['rk_mom'] = d.groupby('date')['gmom'].rank(ascending=False)
    semi = d[(d['ggroup'] == '4530') & (d['date'] >= '2022-06-30')][['date', 'n', 'score', 'rk_score', 'rk_mom', 'r']]
    semi['date'] = semi['date'].dt.strftime('%Y-%m')
    log('\n半导体行业组(4530)：每月在约 24 个行业组中的排名（1 = 最高），r 为下月收益')
    log(semi.round(3).to_string(index=False))
    semi.to_csv('out/semis_case.csv', index=False)

tag = 'holdout' if HOLDOUT else 'dev'
open(f'out/log_07_{tag}.txt', 'w').write('\n'.join(LOG))
