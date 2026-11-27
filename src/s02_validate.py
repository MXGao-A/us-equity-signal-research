"""
第 2 步：用外部标准答案验证数据链。
  A. 全市场市值加权收益  vs  Fama-French 市场收益
  B. 自己复现的 SMB / HML / UMD  vs  Fama-French 公布的因子
  C. 拆股公司专项：收益、市值、每股数据在拆股月无异常
"""
import pandas as pd, numpy as np
from lib import *
LOG = []
def log(*a):
    s = ' '.join(str(x) for x in a); print(s); LOG.append(s)

p = pd.read_parquet('out/panel.parquet')
ff = pd.read_parquet('out/ff.parquet').set_index('date')
p = p.sort_values(['permno', 'date'])
g = p.groupby('permno')
prev_ok = g['date'].shift(1).eq(p['date'] - pd.offsets.MonthEnd(1))
p['me_lag'] = g['mktcap'].shift(1).where(prev_ok)

def vw(df, r='ret', w='me_lag'):
    d = df.dropna(subset=[r, w])
    return (d[r] * d[w]).groupby(d['date']).sum() / d[w].groupby(d['date']).sum()

def cmp(mine, ref, name, start='1990-01-31', end='2025-12-31'):
    x = pd.concat([mine.rename('mine'), ref.rename('ref')], axis=1, sort=True).loc[start:end].dropna()
    d = x['mine'] - x['ref']
    log(f'{name:22s} 相关 {x.corr().iloc[0, 1]:.4f} | 我们的月均 {x.mine.mean() * 100:6.3f}%  标准答案 {x.ref.mean() * 100:6.3f}% '
        f'| 差值均值 {d.mean() * 1e4:6.1f}bp 差值波动 {d.std() * 1e4:6.1f}bp | n={len(x)}')
    return x

# ------------------------------------------------------------ A. 市场
log('=== A. 市场收益 ===')
mkt = vw(p)
cmp(mkt, ff['mktrf'] + ff['rf'], '全市场市值加权')
p['in_univ_lag'] = g['in_univ'].shift(1).where(prev_ok).fillna(False).astype(bool)
cmp(vw(p[p['in_univ_lag']]), ff['mktrf'] + ff['rf'], '前1000只市值加权')
# 用未做退市修正的收益再算一次，看修正的影响
cmp(vw(p, r='ret_raw'), ff['mktrf'] + ff['rf'], '全市场(未修正退市)')

# ------------------------------------------------------------ B. SMB / HML（6 月底分组，持有一年）
log('=== B. 规模与价值因子 ===')
fa = pd.read_parquet('data/funda.parquet')
fa = fa[fa['at'].notna()].copy()
for c in ['at', 'lt', 'seq', 'ceq', 'pstk', 'pstkrv', 'pstkl', 'txditc']:
    fa[c] = pd.to_numeric(fa[c], errors='coerce').astype(float)
fa['gvkey'] = fa['gvkey'].astype(str); fa['datadate'] = pd.to_datetime(fa['datadate'])
be = fa['seq'].fillna(fa['ceq'] + fa['pstk'].fillna(0)).fillna(fa['at'] - fa['lt'])
pref = fa['pstkrv'].fillna(fa['pstkl']).fillna(fa['pstk']).fillna(0)
fa['be'] = be + fa['txditc'].fillna(0) - pref
fa['cy'] = fa['datadate'].dt.year
fa = fa.sort_values(['gvkey', 'datadate']).drop_duplicates(['gvkey', 'cy'], keep='last')[['gvkey', 'cy', 'be']]

june = p[p['date'].dt.month == 6][['permno', 'date', 'gvkey', 'mktcap', 'exch']].copy()
june['y'] = june['date'].dt.year
dec = p[p['date'].dt.month == 12][['permno', 'date', 'mktcap']].copy()
dec['y'] = dec['date'].dt.year + 1
june = june.merge(dec[['permno', 'y', 'mktcap']].rename(columns={'mktcap': 'me_dec'}), on=['permno', 'y'], how='left')
fa['y'] = fa['cy'] + 1
june = june.merge(fa[['gvkey', 'y', 'be']], on=['gvkey', 'y'], how='left')
june['bm'] = np.where((june['be'] > 0) & (june['me_dec'] > 0), june['be'] / june['me_dec'], np.nan)
nyse = june[june['exch'] == 'N']
bp = nyse.groupby('y').agg(sz=('mktcap', 'median'),
                           b30=('bm', lambda s: s.quantile(.3)), b70=('bm', lambda s: s.quantile(.7)))
june = june.join(bp, on='y')
june['S'] = np.where(june['mktcap'] <= june['sz'], 'S', 'B')
june['V'] = np.where(june['bm'].isna(), None, np.where(june['bm'] <= june['b30'], 'L', np.where(june['bm'] > june['b70'], 'H', 'M')))
# 把 6 月的分组带到 当年 7 月 ~ 次年 6 月
p['y'] = np.where(p['date'].dt.month >= 7, p['date'].dt.year, p['date'].dt.year - 1)
q = p.merge(june[['permno', 'y', 'S', 'V']], on=['permno', 'y'], how='inner').dropna(subset=['V'])
pr = wavg(q, 'ret', 'me_lag', ['date', 'S', 'V']).unstack(['S', 'V'])
smb = pr['S'].mean(axis=1) - pr['B'].mean(axis=1)
hml = (pr[('S', 'H')] + pr[('B', 'H')]) / 2 - (pr[('S', 'L')] + pr[('B', 'L')]) / 2
cmp(smb, ff['smb'], '规模因子 SMB', start='1990-07-31')
cmp(hml, ff['hml'], '价值因子 HML', start='1990-07-31')

# ------------------------------------------------------------ B2. UMD（每月分组）
log('=== B2. 动量因子 ===')
R = p.pivot(index='date', columns='permno', values='ret')
full = pd.date_range(R.index.min(), R.index.max(), freq=pd.offsets.MonthEnd()); R = R.reindex(full)
lr = np.log1p(R.clip(lower=-0.9999))
mom = np.expm1(lr.shift(2).rolling(11, min_periods=11).sum())        # 对 t 月的收益：用 t-12 到 t-2 的累计收益（跳过 t-1）
ms = mom.stack().rename('mom').reset_index().rename(columns={'level_0': 'date'})
ms.columns = ['date', 'permno', 'mom']
x = p[['permno', 'date', 'ret', 'me_lag', 'exch']].merge(ms, on=['permno', 'date'], how='left')
x = x.dropna(subset=['mom', 'me_lag', 'ret'])
ny = x[x['exch'] == 'N'].groupby('date').agg(sz=('me_lag', 'median'), m30=('mom', lambda s: s.quantile(.3)),
                                             m70=('mom', lambda s: s.quantile(.7)))
x = x.join(ny, on='date')
x['S'] = np.where(x['me_lag'] <= x['sz'], 'S', 'B')
x['M'] = np.where(x['mom'] <= x['m30'], 'D', np.where(x['mom'] > x['m70'], 'U', 'M'))
pr = wavg(x, 'ret', 'me_lag', ['date', 'S', 'M']).unstack(['S', 'M'])
umd = (pr[('S', 'U')] + pr[('B', 'U')]) / 2 - (pr[('S', 'D')] + pr[('B', 'D')]) / 2
cmp(umd, ff['umd'], '动量因子 UMD')

# ------------------------------------------------------------ C. 拆股专项
log('=== C. 拆股专项 ===')
for name, permno, m in [('英伟达 2024-06 (1拆10)', 86580, '2024-06-30'), ('英伟达 2021-07 (1拆4)', 86580, '2021-07-31'),
                        ('苹果 2020-08 (1拆4)', 14593, '2020-08-31'), ('特斯拉 2022-08 (1拆3)', 93436, '2022-08-31')]:
    d = p[(p['permno'] == permno) & p['date'].between(pd.Timestamp(m) - pd.offsets.MonthEnd(2), pd.Timestamp(m) + pd.offsets.MonthEnd(1))]
    log(name)
    log(d[['date', 'prc', 'shrout', 'mktcap', 'ret', 'cfac', 'sue', 'est1']].assign(date=d['date'].dt.strftime('%Y-%m')).round(3).to_string(index=False))

open('out/log_02.txt', 'w').write('\n'.join(LOG))
