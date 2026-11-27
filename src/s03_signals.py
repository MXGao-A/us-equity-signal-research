"""
第 3 步：计算选股信号，并在每月的股票池内标准化。
输出 out/sig.parquet：股票池（每月市值前 1000）x 月，含原始信号、标准化分数、下月收益。
所有信号都调整成"数值越高，预期越好"的方向；方向按已有文献事先定好，不根据回测结果改。
"""
import pandas as pd, numpy as np, gc
from scipy.stats import norm
LOG = []
def log(*a):
    s = ' '.join(str(x) for x in a); print(s); LOG.append(s)

USE = ['permno', 'date', 'ret', 'ret_fwd', 'prc', 'shrout', 'cfac', 'mktcap', 'rk', 'in_univ', 'gsector', 'ggroup', 'gics_src', 'rf', 'exch',
       'adv3', 'comp_m', 'numup', 'numdown', 'numest', 'est1', 'est2', 'fpe1', 'fpe2', 'be', 'ib_ttm', 'sale_ttm', 'gpa', 'roa', 'ag', 'sg_acc', 'dgm', 'sue']
p = pd.read_parquet('out/panel.parquet', columns=USE).sort_values(['permno', 'date']).reset_index(drop=True)
ff = pd.read_parquet('out/ff.parquet').set_index('date')
months = pd.date_range(p['date'].min(), p['date'].max(), freq=pd.offsets.MonthEnd())
ri = months.get_indexer(p['date'])

def wide(col):
    """长表 -> 宽表（行 = 月份，列 = 股票），缺的月份自动留空"""
    return p.pivot(index='date', columns='permno', values=col).reindex(months)
def put(name, W):
    """宽表算完后，把每只股票每个月的值填回长表"""
    p[name] = W.values[ri, W.columns.get_indexer(p['permno'])]

# ============================================================ 价格类（宽表计算，自动处理缺月）
R = wide('ret')
lr = np.log1p(R.clip(lower=-0.9999))
put('mom12', np.expm1(lr.shift(1).rolling(11, min_periods=11).sum()))    # t-11..t-1，跳过当月
put('mom6', np.expm1(lr.shift(1).rolling(5, min_periods=5).sum()))       # t-5..t-1
put('rev1', -R)                                                          # 短期反转（单列，不进总分）
put('lowvol', -R.rolling(12, min_periods=10).std())
del lr

rf = ff['rf'].reindex(months); mk = ff['mktrf'].reindex(months)
X = R.sub(rf, axis=0)                                                    # 超额收益
Mx = pd.DataFrame(np.where(X.notna(), mk.values[:, None], np.nan), index=X.index, columns=X.columns)
ro = dict(window=36, min_periods=24)
ex, em = X.rolling(**ro).mean(), Mx.rolling(**ro).mean()
cov = (X * Mx).rolling(**ro).mean() - ex * em
varm = (Mx ** 2).rolling(**ro).mean() - em ** 2
varx = (X ** 2).rolling(**ro).mean() - ex ** 2
beta = cov / varm
put('lowbeta', -beta)
put('lowivol', -np.sqrt((varx - beta ** 2 * varm).clip(lower=0)))        # 剔除市场后的波动
del R, X, Mx, ex, em, cov, varm, varx, beta; gc.collect()

SH = np.log(wide('shrout') * wide('cfac'))                               # 拆股调整后的股数
put('lowiss', -(SH - SH.shift(12)))                                      # 过去一年净增发（取负）
del SH
up, dn, ne = wide('numup'), wide('numdown'), wide('numest')
rb = ((up - dn) / ne.where(ne >= 3)).clip(-1, 1)
put('revb', rb.rolling(3, min_periods=2).mean())                         # 上修广度，三个月平均
del up, dn, ne, rb; gc.collect()

# ============================================================ 分析师预期：统一股数口径
g = p.groupby('permno')
cprev = g['cfac'].shift(1)
split_m = p['cfac'].notna() & cprev.notna() & (p['cfac'] != cprev)       # 当月发生了拆股
# 预期的统计日在月中：拆股月里它可能是拆股前口径，也可能是拆股后口径。
# 判断办法：分别按两种口径换算，哪个和上月（同一财年）的预期更接近，就用哪个。
e_new = p['est1'] / p['cfac']; e_old = p['est1'] / cprev
prev_c = g['est1'].shift(1) / cprev                                      # 上月预期按上月月末系数换算
same_fy = p['fpe1'].eq(g['fpe1'].shift(1))
use_old = split_m & same_fy & ((np.log(e_old.abs().clip(lower=1e-6)) - np.log(prev_c.abs().clip(lower=1e-6))).abs()
                               < (np.log(e_new.abs().clip(lower=1e-6)) - np.log(prev_c.abs().clip(lower=1e-6))).abs())
p['cfac_stat'] = np.where(use_old, cprev, p['cfac'])
unk = split_m & ~same_fy
p.loc[unk, 'cfac_stat'] = np.nan                                         # 无法判断的拆股月：预期设为空
p['e1c'] = p['est1'] / p['cfac_stat']; p['e2c'] = p['est2'] / p['cfac_stat']   # 今日股数口径的预期
p['prc_c'] = p['prc'] / p['cfac']                                        # 今日股数口径的股价
log(f'[拆股月] {int(split_m.sum())} 行; 判定为拆股前口径 {int(use_old.sum())}; 无法判断 {int(unk.sum())}')

# 12 个月前瞻每股收益：按距离财年结束的月数，在本财年和下财年之间加权
mleft = ((p['fpe1'].dt.year - p['date'].dt.year) * 12 + (p['fpe1'].dt.month - p['date'].dt.month)).clip(0, 12) / 12
p['fwd_eps'] = np.where(p['e2c'].notna(), mleft * p['e1c'] + (1 - mleft) * p['e2c'], p['e1c'])
p['fep'] = p['fwd_eps'] / p['prc_c']                                     # 预期盈利 / 价格

# 预期修正：同一个财年的预期，现在相比三个月前变了多少（除以三个月前的股价）
t3 = p[['permno', 'date', 'fpe1', 'fpe2', 'e1c', 'e2c', 'prc_c']].copy()
t3['date'] = t3['date'] + pd.offsets.MonthEnd(3)
t3.columns = ['permno', 'date', 'fpe1_3', 'fpe2_3', 'e1c_3', 'e2c_3', 'prc_c_3']
p = p.merge(t3, on=['permno', 'date'], how='left')
old = np.where(p['fpe1'].eq(p['fpe1_3']), p['e1c_3'], np.where(p['fpe1'].eq(p['fpe2_3']), p['e2c_3'], np.nan))
p['erev'] = (p['e1c'] - old) / p['prc_c_3'].where(p['prc_c_3'] > 0)
p = p.drop(columns=['fpe1_3', 'fpe2_3', 'e1c_3', 'e2c_3', 'prc_c_3'])

# ============================================================ 估值与质量（面板里已有的财报数据）
p['bp'] = p['be'] / p['mktcap']
p['ep'] = p['ib_ttm'] / p['mktcap']
p['sp'] = p['sale_ttm'] / p['mktcap']
p['lowag'] = -p['ag']

CATS = {'value':    ['bp', 'ep', 'sp', 'fep'],
        'momentum': ['mom12', 'mom6'],
        'quality':  ['gpa', 'roa', 'lowag', 'dgm', 'lowiss'],
        'earnings': ['sue', 'revb', 'erev', 'sg_acc'],
        'lowrisk':  ['lowbeta', 'lowvol', 'lowivol']}
ALL = [s for v in CATS.values() for s in v] + ['rev1']

# ============================================================ 股票池内标准化
p[ALL] = p[ALL].replace([np.inf, -np.inf], np.nan)

def nscore(s):
    """排名 -> 标准正态分数；缺失保持缺失"""
    r = s.rank(); n = r.notna().sum()
    return pd.Series(norm.ppf(r / (n + 1)), index=s.index)

KEEP = ['permno', 'date', 'ret', 'ret_fwd', 'mktcap', 'prc', 'rk', 'gsector', 'ggroup', 'gics_src', 'rf', 'exch', 'adv3', 'comp_m'] + ALL
def standardize(u):
    """在给定的股票池内，把每个信号转成标准分数：z_ = 全池排名，n_ = 减去所在板块均值后的排名"""
    u = u.copy(); gd = u.groupby('date')
    for s in ALL:
        u['z_' + s] = gd[s].transform(nscore)
        zn = u['z_' + s] - u.groupby(['date', 'gsector'])['z_' + s].transform('mean')
        u['n_' + s] = zn / zn.groupby(u['date']).transform('std')
    for c, sigs in CATS.items():
        for pre in ['z_', 'n_']:
            m = u[[pre + s for s in sigs]].mean(axis=1)                  # 类内等权，缺失的不参与
            u[pre + c] = (m / m.groupby(u['date']).transform('std')).fillna(0)
    return u[KEEP + [c for c in u.columns if c[:2] in ('z_', 'n_')]]

since = p['date'] >= '1990-01-31'
u = standardize(p[p['in_univ'] & since])                                 # 大盘：每月市值前 1000
u.to_parquet('out/sig.parquet')
liquid_price = p['prc'] >= 5                                             # 中小盘额外要求股价不低于 5 美元
standardize(p[p['rk'].between(1001, 2000) & liquid_price & since]).to_parquet('out/sig_mid.parquet')
standardize(p[p['rk'].between(2001, 3000) & liquid_price & since]).to_parquet('out/sig_small.parquet')
cov = u.assign(dec=(u['date'].dt.year // 10 * 10)).groupby('dec')[ALL].apply(lambda d: d.notna().mean()).round(2)
log('[信号覆盖率，按年代]'); log(cov.T.to_string())
import json; json.dump(CATS, open('out/cats.json', 'w'))
open('out/log_03.txt', 'w').write('\n'.join(LOG))
