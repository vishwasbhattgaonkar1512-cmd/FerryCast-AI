# FerryCast-AI — Data Quality Report

**Dataset:** `data/raw/Toronto Island Ferry Tickets.csv`  
**Generated:** Phase 1 — Data Understanding  

---

## 1. Dataset Overview

| Metric | Value |
|---|---|
| Total Records | 261,538 |
| Columns | 4 (`_id`, `Timestamp`, `Redemption Count`, `Sales Count`) |
| Date Range | `2015-05-01 13:30:00` to `2025-12-21 22:30:00` |
| Missing Values (nulls) | 0 across all columns |
| Full-Row Duplicates | 0 |
| Duplicate Timestamps | 0 |
| Unparseable Timestamps | 0 |
| Negative Values | 0 |

---

## 2. Timestamp Frequency & Missing Interval Analysis

- **Expected 15-minute intervals** between `2015-05-01 13:30:00` and `2025-12-21 22:30:00`: **373,189**
- **Observed 15-minute intervals:** **261,538** (70.08%)
- **Missing 15-minute intervals:** **111,651** (29.92%)

### Key Finding: Why Intervals Are Missing
In the raw dataset, **0 records (0.00%)** have both `Sales Count == 0` and `Redemption Count == 0`. Whenever an interval had zero sales *and* zero redemptions (for example, overnight non-operating hours or off-season closures), the source system did not emit a row.

Therefore, missing 15-minute intervals are **not** random sensor dropouts; they represent **unrecorded zero-activity / non-operating intervals**.

### Preprocessing Strategy
1. Reindex onto a complete 15-minute chronological grid (`freq="15min"`).
2. Add an explicit boolean/binary flag `is_observed` (`1` for originally recorded intervals, `0` for reconstructed intervals).
3. Fill reconstructed `Sales Count` and `Redemption Count` with `0` **only** alongside `is_observed = 0`, preserving the distinction between observed intervals and reconstructed non-operating/zero-activity intervals.

---

## 3. Statistical Summary

| Statistic | Sales Count | Redemption Count |
|---|---:|---:|
| Mean | 49.60 | 48.89 |
| Std Dev | 99.86 | 104.55 |
| Min | 0 | 0 |
| 25% (Q1) | 3 | 3 |
| 50% (Median) | 13 | 11 |
| 75% (Q3) | 48 | 40 |
| 90% | 145 | 143 |
| 95% | 243 | 256 |
| 99% | 458 | 508 |
| 99.9% | 707.93 | 736.46 |
| Max | 7,229 | 7,216 |

- **Zero-value counts (within observed rows):**
  - `Sales Count == 0`: 20,548 (7.86%)
  - `Redemption Count == 0`: 27,830 (10.64%)
  - Both `== 0`: 0 (0.00%)

---

## 4. Outlier Investigation

- **Maximum values:** Both `Sales Count` (7,229) and `Redemption Count` (7,216) peak at the exact same timestamp: **`2023-08-15 20:15:00`**.
- **99.9th percentile:** 707.93 (Sales) and 736.46 (Redemption).
- **262 records** exceed the 99.9th percentile for each target.
- **Decision:** Do **not** blindly remove extreme values. High-volume summer evening spikes (e.g., concerts, festivals, batch reconciliation) represent real operational stress scenarios. Tree-based models and quantile/residual-based prediction intervals handle heavy-tailed demand naturally.

---

## 5. Remaining Limitations

1. **No external covariates:** Weather, holidays, special events, and ferry schedule/capacity data are not present in the CSV.
2. **Batch/reconciliation spikes:** Extreme single-interval spikes (e.g., >7,000 tickets in 15 minutes) may reflect batch ticket processing rather than physical boarding within 15 minutes.
3. **No ferry capacity data:** Peak-demand alerts must be framed as **statistical demand levels**, not physical vessel capacity or safety limits.
