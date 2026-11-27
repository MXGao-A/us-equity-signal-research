# Input data

The pipeline reads twelve Parquet files from this folder. They are not included: the CRSP, Compustat and I/B/E/S tables are licensed through [WRDS](https://wrds-www.wharton.upenn.edu/) and cannot be redistributed.

| File | Source | Content |
| --- | --- | --- |
| `msf.parquet` | `crsp.msf_v2` | Monthly prices, returns, shares, volume, exchange and share-type flags |
| `dl.parquet` | `crsp.msedelist` | Delisting codes and delisting returns |
| `adj.parquet` | CRSP | Cumulative share adjustment factors |
| `link.parquet` | `crsp.ccmxpf_linktable` | CRSP–Compustat link with validity dates |
| `gics.parquet` | `comp.co_hgic` | Historical GICS sector and industry group |
| `funda.parquet` | `comp.funda` | Annual fundamentals (book equity) |
| `fundq.parquet` | `comp.fundq` | Quarterly fundamentals with announcement dates and adjustment factors |
| `ibes.parquet` | `ibes.statsum_epsus` | Monthly consensus EPS estimates, split-adjusted |
| `ibes_unadj.parquet` | `ibes.statsumu_epsus` | Monthly consensus EPS estimates, unadjusted |
| `iblink.parquet` | `wrdsapps.ibcrsphist` | I/B/E/S–CRSP link |
| `ff.parquet` | `ff.factors_monthly` | Fama-French factors and the risk-free rate |
| `macro.parquet` | FRED | Monthly macro series used in step 6 |

Common-stock filter applied to `crsp.msf_v2`: US-incorporated common shares of operating companies listed on NYSE, NYSE American or Nasdaq, regular-way trading, active status.
