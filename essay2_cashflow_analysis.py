"""
Essay 2 — Cash Flow Validation Analysis
========================================
Hypothesis: Culture war events that destroy market cap (negative CARs) should
show deteriorating cash flows in subsequent SEC filings, confirming the market
was pricing in real operational damage.

Approach:
  1. Pull cash flow data from SEC EDGAR XBRL for the 76 domestic Essay 2 tickers
  2. For each culture war event, find the last 10-K/10-Q BEFORE the event (baseline)
  3. Find the first filings AFTER the event at ~10, 30, 60, 90 day intervals
  4. Compute changes in operating, investing, and financing cash flows
  5. Correlate cash flow deterioration with CARs
"""

import os
import sys
import time
import json
import sqlite3
import logging
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import numpy as np
import requests
from scipy import stats
from scipy.stats.mstats import winsorize as scipy_winsorize
from dotenv import load_dotenv

# ── Setup ────────────────────────────────────────────────────────────────────
load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger(__name__)

DB_PATH = Path(__file__).parent / 'data' / 'signals_systems.db'
CACHE_DIR = Path(__file__).parent / 'data' / 'cashflow_cache'
CACHE_DIR.mkdir(parents=True, exist_ok=True)

SEC_USER_AGENT = os.getenv('SEC_USER_AGENT', 'SignalsAndSystems/1.0')

# Cash flow XBRL concepts to extract
CASHFLOW_CONCEPTS = [
    # Operating activities
    ('NetCashProvidedByOperatingActivities', 'CF_OPERATING'),
    ('NetCashProvidedByUsedInOperatingActivities', 'CF_OPERATING'),
    # Investing activities
    ('NetCashProvidedByInvestingActivities', 'CF_INVESTING'),
    ('NetCashProvidedByUsedInInvestingActivities', 'CF_INVESTING'),
    # Financing activities
    ('NetCashProvidedByFinancingActivities', 'CF_FINANCING'),
    ('NetCashProvidedByUsedInFinancingActivities', 'CF_FINANCING'),
    # Capital expenditures (for free cash flow)
    ('PaymentsToAcquirePropertyPlantAndEquipment', 'CAPEX'),
    ('CapitalExpenditureDiscontinuedOperations', 'CAPEX'),
    # Revenue and net income for context
    ('Revenues', 'REVENUE'),
    ('RevenueFromContractWithCustomerExcludingAssessedTax', 'REVENUE'),
    ('SalesRevenueNet', 'REVENUE'),
    ('NetIncomeLoss', 'NET_INCOME'),
]


# ── SEC EDGAR Data Pull ──────────────────────────────────────────────────────

def _sec_request(url: str) -> dict | None:
    """Rate-limited SEC EDGAR request."""
    headers = {
        'User-Agent': SEC_USER_AGENT,
        'Accept-Encoding': 'gzip, deflate',
    }
    if 'data.sec.gov' in url:
        headers['Host'] = 'data.sec.gov'
    try:
        time.sleep(0.12)  # SEC rate limit
        resp = requests.get(url, headers=headers, timeout=30)
        if resp.status_code == 200:
            return resp.json()
        else:
            logger.warning("SEC %s for %s", resp.status_code, url)
            return None
    except Exception as e:
        logger.warning("SEC request failed: %s", e)
        return None


def pull_cashflow_for_ticker(ticker: str, cik: str) -> pd.DataFrame:
    """Pull cash flow data from SEC EDGAR XBRL for a single ticker."""
    cache_file = CACHE_DIR / f"{ticker}_{cik}.json"

    # Use cache if < 24h old
    if cache_file.exists():
        age = time.time() - cache_file.stat().st_mtime
        if age < 86400:
            with open(cache_file) as f:
                cached = json.load(f)
            if cached:
                return pd.DataFrame(cached)
            return pd.DataFrame()

    cik_padded = str(cik).zfill(10)
    url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik_padded}.json"
    facts = _sec_request(url)

    if not facts:
        cache_file.write_text('[]')
        return pd.DataFrame()

    us_gaap = facts.get('facts', {}).get('us-gaap', {})
    if not us_gaap:
        cache_file.write_text('[]')
        return pd.DataFrame()

    rows = {}  # keyed by (form, end_date)

    for concept_name, col_name in CASHFLOW_CONCEPTS:
        concept = us_gaap.get(concept_name)
        if concept is None:
            continue

        units = concept.get('units', {})
        unit_data = units.get('USD') or units.get('USD/shares')
        if not unit_data:
            continue

        for entry in unit_data:
            form = entry.get('form', '')
            if form not in ('10-K', '10-Q', '10-K/A', '10-Q/A'):
                continue

            end_date = entry.get('end', '')
            start_date = entry.get('start', '')
            if not end_date:
                continue

            key = (form.replace('/A', ''), end_date)
            if key not in rows:
                rows[key] = {
                    'TICKER': ticker,
                    'CIK': cik,
                    'FORM_TYPE': key[0],
                    'PERIOD_END': end_date,
                    'PERIOD_START': start_date,
                    'FILED': entry.get('filed', ''),
                }

            # First value wins per concept
            if col_name not in rows[key]:
                rows[key][col_name] = entry.get('val')

    if not rows:
        cache_file.write_text('[]')
        return pd.DataFrame()

    records = list(rows.values())
    with open(cache_file, 'w') as f:
        json.dump(records, f)

    df = pd.DataFrame(records)
    return df


def pull_all_cashflow(tickers_ciks: dict) -> pd.DataFrame:
    """Pull cash flow data for all tickers."""
    all_dfs = []
    total = len(tickers_ciks)

    for i, (ticker, cik) in enumerate(tickers_ciks.items(), 1):
        if i % 10 == 0 or i == 1:
            logger.info("Pulling cash flow: %d/%d (%s)", i, total, ticker)
        df = pull_cashflow_for_ticker(ticker, str(cik))
        if not df.empty:
            all_dfs.append(df)

    if not all_dfs:
        return pd.DataFrame()

    combined = pd.concat(all_dfs, ignore_index=True)

    # Parse dates
    for col in ['PERIOD_END', 'FILED']:
        if col in combined.columns:
            combined[col] = pd.to_datetime(combined[col], errors='coerce')

    # Compute free cash flow
    if 'CF_OPERATING' in combined.columns and 'CAPEX' in combined.columns:
        combined['FREE_CASH_FLOW'] = combined['CF_OPERATING'] - combined['CAPEX'].abs()

    # CF margin
    if 'CF_OPERATING' in combined.columns and 'REVENUE' in combined.columns:
        combined['CF_MARGIN'] = combined['CF_OPERATING'] / combined['REVENUE'].replace(0, np.nan)

    combined = combined.sort_values(['TICKER', 'PERIOD_END']).reset_index(drop=True)
    return combined


# ── Event-Filing Alignment ───────────────────────────────────────────────────

def _find_yoy_prior(tk_cf: pd.DataFrame, target_period_end: pd.Timestamp) -> pd.Series | None:
    """Find the same-quarter filing from ~1 year prior for YoY comparison."""
    target_month = target_period_end.month
    target_year = target_period_end.year - 1

    # Look for filings in the same quarter of the prior year (±45 days)
    yoy_target = target_period_end - timedelta(days=365)
    candidates = tk_cf[
        (tk_cf['PERIOD_END'] >= yoy_target - timedelta(days=45)) &
        (tk_cf['PERIOD_END'] <= yoy_target + timedelta(days=45))
    ]
    if candidates.empty:
        return None
    # Pick the closest
    candidates = candidates.copy()
    candidates['_dist'] = (candidates['PERIOD_END'] - yoy_target).abs()
    return candidates.sort_values('_dist').iloc[0]


def align_events_to_filings(events_df: pd.DataFrame, cashflow_df: pd.DataFrame,
                            windows: list = [10, 30, 60, 90]) -> pd.DataFrame:
    """
    For each culture war event, find:
      - BASELINE: last filing with PERIOD_END before the event date
      - POST filings: first filing with PERIOD_END after event + N days
      - YOY_PRIOR: same quarter one year before the POST filing (for YoY normalization)

    Computes both sequential changes (baseline→post) and YoY changes.
    """
    results = []

    cf_metrics = ['CF_OPERATING', 'CF_INVESTING', 'CF_FINANCING',
                  'CAPEX', 'FREE_CASH_FLOW', 'REVENUE', 'NET_INCOME', 'CF_MARGIN']

    for _, event in events_df.iterrows():
        ticker = event['TICKER']
        event_date = pd.to_datetime(event['EVENT_DATE'])
        event_id = event['EVENT_ID']
        car_values = {w: event.get(f'CAR_{w}') for w in windows}

        # Get this ticker's filings
        tk_cf = cashflow_df[cashflow_df['TICKER'] == ticker].copy()
        if tk_cf.empty:
            continue

        tk_cf = tk_cf.sort_values('PERIOD_END')

        # BASELINE: last filing period ending BEFORE the event
        baseline_filings = tk_cf[tk_cf['PERIOD_END'] < event_date]
        if baseline_filings.empty:
            continue
        baseline = baseline_filings.iloc[-1]

        for window in windows:
            cutoff = event_date + timedelta(days=window)
            post_filings = tk_cf[tk_cf['PERIOD_END'] >= cutoff]

            if post_filings.empty:
                continue

            post = post_filings.iloc[0]

            # Find YoY prior (same quarter, 1 year before the POST filing)
            yoy_prior = _find_yoy_prior(tk_cf, post['PERIOD_END'])

            row = {
                'TICKER': ticker,
                'EVENT_ID': event_id,
                'EVENT_DATE': event_date,
                'WINDOW_DAYS': window,
                'CAR': car_values.get(window),
                'BASELINE_PERIOD_END': baseline['PERIOD_END'],
                'BASELINE_FORM': baseline.get('FORM_TYPE'),
                'POST_PERIOD_END': post['PERIOD_END'],
                'POST_FORM': post.get('FORM_TYPE'),
                'DAYS_BASELINE_TO_POST': (post['PERIOD_END'] - baseline['PERIOD_END']).days,
            }

            if yoy_prior is not None:
                row['YOY_PRIOR_PERIOD_END'] = yoy_prior['PERIOD_END']

            # Compute sequential changes (baseline→post) and YoY changes
            for metric in cf_metrics:
                base_val = baseline.get(metric)
                post_val = post.get(metric)

                # Sequential: baseline → post
                if pd.notna(base_val) and pd.notna(post_val):
                    row[f'{metric}_BASELINE'] = base_val
                    row[f'{metric}_POST'] = post_val
                    row[f'{metric}_CHG'] = post_val - base_val
                    if base_val != 0:
                        row[f'{metric}_PCT_CHG'] = (post_val - base_val) / abs(base_val)

                # YoY: same quarter prior year → post (controls for seasonality/growth)
                if yoy_prior is not None:
                    yoy_val = yoy_prior.get(metric)
                    if pd.notna(yoy_val) and pd.notna(post_val):
                        row[f'{metric}_YOY_PRIOR'] = yoy_val
                        row[f'{metric}_YOY_CHG'] = post_val - yoy_val
                        if yoy_val != 0:
                            row[f'{metric}_YOY_PCT'] = (post_val - yoy_val) / abs(yoy_val)

            results.append(row)

    return pd.DataFrame(results)


# ── Winsorization ────────────────────────────────────────────────────────────

WINSORIZE_LIMITS = (0.05, 0.05)  # 5th/95th percentile trim


def winsorize_df(df: pd.DataFrame, pct_cols: list[str] | None = None) -> pd.DataFrame:
    """Winsorize percentage-change columns at 5th/95th percentiles in-place."""
    df = df.copy()
    if pct_cols is None:
        pct_cols = [c for c in df.columns if any(
            c.endswith(s) for s in ('_PCT_CHG', '_YOY_PCT', '_YOY_DIFF', '_SEQ_DIFF')
        )]
    for col in pct_cols:
        if col not in df.columns:
            continue
        mask = df[col].notna()
        if mask.sum() < 10:
            continue
        vals = df.loc[mask, col].values
        df.loc[mask, col] = scipy_winsorize(vals, limits=WINSORIZE_LIMITS)
    return df


# ── Statistical Analysis ─────────────────────────────────────────────────────

def analyze_cashflow_changes(aligned_df: pd.DataFrame) -> dict:
    """Run the full statistical analysis."""
    results = {}

    cf_metrics = ['CF_OPERATING', 'CF_INVESTING', 'CF_FINANCING',
                  'FREE_CASH_FLOW', 'REVENUE', 'NET_INCOME', 'CF_MARGIN']
    windows = sorted(aligned_df['WINDOW_DAYS'].unique())

    # ── 1. YoY Summary (controls for seasonality & growth) ─────────────
    print("\n" + "=" * 80)
    print("  ESSAY 2 CASH FLOW VALIDATION ANALYSIS")
    print("  Culture War Events → Post-Event Cash Flow Deterioration")
    print("  (Year-over-Year changes control for seasonality & natural growth)")
    print("=" * 80)

    summary_rows = []
    for change_type, suffix, label_prefix in [
        ('YoY', '_YOY_PCT', 'YoY'),
        ('Sequential', '_PCT_CHG', 'Seq'),
    ]:
        print(f"\n{'━' * 80}")
        print(f"  {change_type.upper()} CHANGES {'(same quarter prior year → post)' if change_type == 'YoY' else '(last pre-event filing → post)'}")
        print(f"{'━' * 80}")

        for window in windows:
            wdf = aligned_df[aligned_df['WINDOW_DAYS'] == window]
            print(f"\n{'─' * 70}")
            print(f"  POST-EVENT WINDOW: {window} DAYS  (N = {len(wdf)} event-filings)")
            print(f"{'─' * 70}")

            for metric in cf_metrics:
                chg_col = f'{metric}{suffix}'
                if chg_col not in wdf.columns:
                    continue
                vals = wdf[chg_col].dropna()
                if len(vals) < 5:
                    continue

                mean_chg = vals.mean()
                median_chg = vals.median()
                t_stat, p_val = stats.ttest_1samp(vals, 0)
                n_negative = (vals < 0).sum()
                pct_negative = n_negative / len(vals) * 100

                try:
                    w_stat, w_pval = stats.wilcoxon(vals)
                except Exception:
                    w_stat, w_pval = np.nan, np.nan

                label = metric.replace('_', ' ').title()
                sig = "***" if p_val < 0.01 else "**" if p_val < 0.05 else "*" if p_val < 0.10 else ""

                print(f"  {label:25s}  Mean: {mean_chg:+8.2%}  Median: {median_chg:+8.2%}  "
                      f"t={t_stat:+6.2f} p={p_val:.4f}{sig}  "
                      f"Decline: {pct_negative:.0f}% ({n_negative}/{len(vals)})")

                summary_rows.append({
                    'CHANGE_TYPE': change_type,
                    'WINDOW': window,
                    'METRIC': metric,
                    'N': len(vals),
                    'MEAN_PCT_CHG': mean_chg,
                    'MEDIAN_PCT_CHG': median_chg,
                    'T_STAT': t_stat,
                    'P_VALUE': p_val,
                    'WILCOXON_P': w_pval,
                    'PCT_DECLINING': pct_negative,
                    'N_DECLINING': n_negative,
                })

    results['summary'] = pd.DataFrame(summary_rows)

    # ── 2. CAR vs Cash Flow correlation ──────────────────────────────────
    print(f"\n\n{'=' * 80}")
    print("  CAR ↔ CASH FLOW CHANGE CORRELATION")
    print("  (Do worse stock reactions predict worse cash flow deterioration?)")
    print("=" * 80)

    corr_rows = []
    for change_type, suffix in [('YoY', '_YOY_PCT'), ('Sequential', '_PCT_CHG')]:
        print(f"\n  ── {change_type} Changes ──")
        for window in windows:
            wdf = aligned_df[aligned_df['WINDOW_DAYS'] == window]
            print(f"\n  Window: {window} days")

            for metric in ['CF_OPERATING', 'FREE_CASH_FLOW', 'REVENUE', 'NET_INCOME']:
                chg_col = f'{metric}{suffix}'
                if chg_col not in wdf.columns or 'CAR' not in wdf.columns:
                    continue
                valid = wdf[['CAR', chg_col]].dropna()
                if len(valid) < 10:
                    continue

                r, p = stats.pearsonr(valid['CAR'], valid[chg_col])
                rho, rho_p = stats.spearmanr(valid['CAR'], valid[chg_col])

                label = metric.replace('_', ' ').title()
                sig = "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""

                print(f"    {label:25s}  Pearson r={r:+.3f} (p={p:.4f}{sig})  "
                      f"Spearman ρ={rho:+.3f} (p={rho_p:.4f})")

                corr_rows.append({
                    'CHANGE_TYPE': change_type,
                    'WINDOW': window,
                    'METRIC': metric,
                    'N': len(valid),
                    'PEARSON_R': r,
                    'PEARSON_P': p,
                    'SPEARMAN_RHO': rho,
                    'SPEARMAN_P': rho_p,
                })

    results['correlations'] = pd.DataFrame(corr_rows)

    # ── 3. Magnitude buckets: worst CARs → worst cash flows? ─────────────
    print(f"\n\n{'=' * 80}")
    print("  CAR SEVERITY BUCKETS → CASH FLOW OUTCOMES")
    print("  (Tercile analysis: do the worst-hit stocks show worst cash flow?)")
    print("=" * 80)

    bucket_rows = []
    for change_type, suffix in [('YoY', '_YOY_PCT'), ('Sequential', '_PCT_CHG')]:
        print(f"\n  ── {change_type} Changes ──")
        for window in windows:
            wdf = aligned_df[aligned_df['WINDOW_DAYS'] == window].copy()
            ocf_col = f'CF_OPERATING{suffix}'
            fcf_col = f'FREE_CASH_FLOW{suffix}'
            rev_col = f'REVENUE{suffix}'
            ni_col = f'NET_INCOME{suffix}'

            cols_needed = ['CAR', ocf_col]
            cols_avail = [c for c in cols_needed if c in wdf.columns]
            if len(cols_avail) < 2:
                continue
            valid = wdf[['CAR', ocf_col, fcf_col, rev_col, ni_col]].dropna(subset=['CAR', ocf_col]) if all(c in wdf.columns for c in [ocf_col, fcf_col, rev_col, ni_col]) else wdf[cols_avail].dropna()
            if len(valid) < 15:
                continue

            valid['CAR_TERCILE'] = pd.qcut(valid['CAR'], 3, labels=['Worst', 'Middle', 'Best'])

            print(f"\n  Window: {window} days (N={len(valid)})")
            for tercile in ['Worst', 'Middle', 'Best']:
                subset = valid[valid['CAR_TERCILE'] == tercile]
                n = len(subset)
                car_mean = subset['CAR'].mean()
                ocf_chg = subset[ocf_col].mean() if ocf_col in subset else np.nan
                fcf_chg = subset[fcf_col].mean() if fcf_col in subset else np.nan
                rev_chg = subset[rev_col].mean() if rev_col in subset else np.nan

                print(f"    {tercile:8s} (N={n:3d}, mean CAR={car_mean:+.2%}):  "
                      f"OCF Δ={ocf_chg:+.2%}  FCF Δ={fcf_chg:+.2%}  Rev Δ={rev_chg:+.2%}")

                bucket_rows.append({
                    'CHANGE_TYPE': change_type,
                    'WINDOW': window,
                    'CAR_TERCILE': tercile,
                    'N': n,
                    'MEAN_CAR': car_mean,
                    'MEAN_OCF_CHG': ocf_chg,
                    'MEAN_FCF_CHG': fcf_chg,
                    'MEAN_REV_CHG': rev_chg,
                })

    results['buckets'] = pd.DataFrame(bucket_rows)

    # ── 4. Sign concordance: negative CAR → negative CF change? ──────────
    print(f"\n\n{'=' * 80}")
    print("  SIGN CONCORDANCE")
    print("  (% of events where negative CAR coincides with declining cash flow)")
    print("=" * 80)

    concordance_rows = []
    for change_type, suffix in [('YoY', '_YOY_CHG'), ('Sequential', '_CHG')]:
        print(f"\n  ── {change_type} Changes ──")
        for window in windows:
            wdf = aligned_df[aligned_df['WINDOW_DAYS'] == window]
            print(f"\n  Window: {window} days")

            for metric in ['CF_OPERATING', 'FREE_CASH_FLOW', 'REVENUE', 'NET_INCOME']:
                chg_col = f'{metric}{suffix}'
                if chg_col not in wdf.columns or 'CAR' not in wdf.columns:
                    continue
                valid = wdf[['CAR', chg_col]].dropna()
                if len(valid) < 10:
                    continue

                neg_car = valid['CAR'] < 0
                neg_cf = valid[chg_col] < 0
                concordant = (neg_car & neg_cf).sum()
                neg_car_total = neg_car.sum()

                if neg_car_total > 0:
                    hit_rate = concordant / neg_car_total * 100
                else:
                    hit_rate = np.nan

                label = metric.replace('_', ' ').title()
                print(f"    {label:25s}  {concordant}/{neg_car_total} neg-CAR events also had "
                      f"declining CF ({hit_rate:.1f}%)")

                concordance_rows.append({
                    'CHANGE_TYPE': change_type,
                    'WINDOW': window,
                    'METRIC': metric,
                    'N_NEG_CAR': neg_car_total,
                    'N_CONCORDANT': concordant,
                    'HIT_RATE_PCT': hit_rate,
                })

    results['concordance'] = pd.DataFrame(concordance_rows)

    return results


# ── Main ─────────────────────────────────────────────────────────────────────

def analyze_matched_pairs(treat_aligned: pd.DataFrame, ctrl_aligned: pd.DataFrame,
                          pairs_df: pd.DataFrame, winsorized: bool = False) -> dict:
    """
    Matched-pair diff-in-diff: for each event, compute
      DIFF = treatment CF change - control CF change
    If culture war events cause real cash flow damage, DIFF should be negative.
    """
    results = {}
    cf_metrics = ['CF_OPERATING', 'FREE_CASH_FLOW', 'REVENUE', 'NET_INCOME', 'CF_MARGIN']
    windows = sorted(treat_aligned['WINDOW_DAYS'].unique())

    # Build lookup: (EVENT_ID, WINDOW_DAYS) → row
    treat_lookup = treat_aligned.set_index(['EVENT_ID', 'WINDOW_DAYS'])
    ctrl_lookup = ctrl_aligned.set_index(['EVENT_ID', 'WINDOW_DAYS'])

    # ── Build matched diff dataframe ─────────────────────────────────────
    diff_rows = []
    for _, pair in pairs_df.iterrows():
        event_id = pair['EVENT_ID']
        for window in windows:
            key = (event_id, window)
            if key not in treat_lookup.index or key not in ctrl_lookup.index:
                continue
            t_row = treat_lookup.loc[key]
            c_row = ctrl_lookup.loc[key]

            # Handle duplicate index entries (take first)
            if isinstance(t_row, pd.DataFrame):
                t_row = t_row.iloc[0]
            if isinstance(c_row, pd.DataFrame):
                c_row = c_row.iloc[0]

            row = {
                'EVENT_ID': event_id,
                'EVENT_DATE': t_row.get('EVENT_DATE'),
                'TREATMENT': pair['TREATMENT_TICKER'],
                'CONTROL': pair['CONTROL_TICKER'],
                'WINDOW_DAYS': window,
                'CAR_TREATMENT': t_row.get('CAR'),
            }

            for metric in cf_metrics:
                # YoY diffs
                t_yoy = t_row.get(f'{metric}_YOY_PCT')
                c_yoy = c_row.get(f'{metric}_YOY_PCT')
                if pd.notna(t_yoy) and pd.notna(c_yoy):
                    row[f'{metric}_YOY_TREAT'] = t_yoy
                    row[f'{metric}_YOY_CTRL'] = c_yoy
                    row[f'{metric}_YOY_DIFF'] = t_yoy - c_yoy

                # Sequential diffs
                t_seq = t_row.get(f'{metric}_PCT_CHG')
                c_seq = c_row.get(f'{metric}_PCT_CHG')
                if pd.notna(t_seq) and pd.notna(c_seq):
                    row[f'{metric}_SEQ_TREAT'] = t_seq
                    row[f'{metric}_SEQ_CTRL'] = c_seq
                    row[f'{metric}_SEQ_DIFF'] = t_seq - c_seq

            diff_rows.append(row)

    diff_df = pd.DataFrame(diff_rows)
    if diff_df.empty:
        logger.warning("No matched pairs could be aligned.")
        return results

    # Winsorize diff columns
    if winsorized:
        diff_df = winsorize_df(diff_df)

    # ── Print matched-pair results ───────────────────────────────────────
    w_label = " (WINSORIZED 5/95)" if winsorized else ""
    print(f"\n\n{'=' * 80}")
    print(f"  MATCHED-PAIR DIFF-IN-DIFF: TREATMENT vs CONTROL CASH FLOW{w_label}")
    print("  (Negative DIFF = treatment firm's CF deteriorated MORE than control)")
    print("=" * 80)

    mp_rows = []
    for change_type, suffix in [('YoY', '_YOY_DIFF'), ('Sequential', '_SEQ_DIFF')]:
        print(f"\n{'━' * 80}")
        print(f"  {change_type.upper()} DIFF (Treatment Δ - Control Δ)")
        print(f"{'━' * 80}")

        for window in windows:
            wdf = diff_df[diff_df['WINDOW_DAYS'] == window]
            print(f"\n{'─' * 70}")
            print(f"  WINDOW: {window} DAYS  (N pairs = {len(wdf)})")
            print(f"{'─' * 70}")

            for metric in cf_metrics:
                col = f'{metric}{suffix}'
                if col not in wdf.columns:
                    continue
                vals = wdf[col].dropna()
                if len(vals) < 5:
                    continue

                mean_diff = vals.mean()
                median_diff = vals.median()
                t_stat, p_val = stats.ttest_1samp(vals, 0)
                try:
                    w_stat, w_pval = stats.wilcoxon(vals)
                except Exception:
                    w_stat, w_pval = np.nan, np.nan

                n_neg = (vals < 0).sum()
                pct_neg = n_neg / len(vals) * 100

                label = metric.replace('_', ' ').title()
                sig = "***" if p_val < 0.01 else "**" if p_val < 0.05 else "*" if p_val < 0.10 else ""

                # Direction indicator
                direction = "WORSE" if median_diff < 0 else "better"

                print(f"  {label:25s}  Mean: {mean_diff:+8.2%}  Median: {median_diff:+8.2%}  "
                      f"t={t_stat:+6.2f} p={p_val:.4f}{sig}  "
                      f"Treatment worse: {pct_neg:.0f}% ({n_neg}/{len(vals)})  [{direction}]")

                mp_rows.append({
                    'CHANGE_TYPE': change_type,
                    'WINDOW': window,
                    'METRIC': metric,
                    'N_PAIRS': len(vals),
                    'MEAN_DIFF': mean_diff,
                    'MEDIAN_DIFF': median_diff,
                    'T_STAT': t_stat,
                    'P_VALUE': p_val,
                    'WILCOXON_P': w_pval,
                    'PCT_TREATMENT_WORSE': pct_neg,
                })

    key_prefix = 'matched_pairs_w' if winsorized else 'matched_pairs'
    results[key_prefix] = pd.DataFrame(mp_rows)

    # ── Matched-pair CAR↔CF-diff correlation ────────────────────────────
    print(f"\n\n{'=' * 80}")
    print(f"  MATCHED-PAIR: CAR ↔ CF DIFF CORRELATION{w_label}")
    print("  (Do worse stock reactions predict larger CF underperformance vs control?)")
    print("=" * 80)

    mp_corr_rows = []
    for change_type, suffix in [('YoY', '_YOY_DIFF'), ('Sequential', '_SEQ_DIFF')]:
        print(f"\n  ── {change_type} Diffs ──")
        for window in windows:
            wdf = diff_df[diff_df['WINDOW_DAYS'] == window]
            print(f"\n  Window: {window} days")

            for metric in ['CF_OPERATING', 'FREE_CASH_FLOW', 'REVENUE', 'NET_INCOME']:
                col = f'{metric}{suffix}'
                if col not in wdf.columns or 'CAR_TREATMENT' not in wdf.columns:
                    continue
                valid = wdf[['CAR_TREATMENT', col]].dropna()
                if len(valid) < 10:
                    continue

                r, p = stats.pearsonr(valid['CAR_TREATMENT'], valid[col])
                rho, rho_p = stats.spearmanr(valid['CAR_TREATMENT'], valid[col])

                label = metric.replace('_', ' ').title()
                sig = "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""

                print(f"    {label:25s}  Pearson r={r:+.3f} (p={p:.4f}{sig})  "
                      f"Spearman ρ={rho:+.3f} (p={rho_p:.4f})")

                mp_corr_rows.append({
                    'CHANGE_TYPE': change_type,
                    'WINDOW': window,
                    'METRIC': metric,
                    'N': len(valid),
                    'PEARSON_R': r,
                    'PEARSON_P': p,
                    'SPEARMAN_RHO': rho,
                    'SPEARMAN_P': rho_p,
                })

    corr_key = 'matched_pair_correlations_w' if winsorized else 'matched_pair_correlations'
    results[corr_key] = pd.DataFrame(mp_corr_rows)

    # ── Event-level detail for biggest impacts ──────────────────────────
    print(f"\n\n{'=' * 80}")
    print(f"  TOP 10 WORST MATCHED-PAIR CASH FLOW GAPS (90-day YoY){w_label}")
    print("  (Treatment firm underperformed control the most)")
    print("=" * 80)

    w90 = diff_df[diff_df['WINDOW_DAYS'] == 90].copy()
    ocf_col = 'CF_OPERATING_YOY_DIFF'
    if ocf_col in w90.columns:
        worst = w90.dropna(subset=[ocf_col]).nsmallest(10, ocf_col)
        for _, row in worst.iterrows():
            t_chg = row.get('CF_OPERATING_YOY_TREAT', np.nan)
            c_chg = row.get('CF_OPERATING_YOY_CTRL', np.nan)
            diff = row[ocf_col]
            car = row.get('CAR_TREATMENT', np.nan)
            print(f"  {row['TREATMENT']:6s} vs {row['CONTROL']:6s}  "
                  f"Event: {str(row.get('EVENT_DATE', ''))[:10]}  "
                  f"CAR={car:+.2%}  "
                  f"Treat OCF YoY={t_chg:+.2%}  Ctrl={c_chg:+.2%}  "
                  f"DIFF={diff:+.2%}")

    detail_key = 'diff_detail_w' if winsorized else 'diff_detail'
    results[detail_key] = diff_df
    return results


def main():
    conn = sqlite3.connect(DB_PATH)

    # 1. Load Essay 2 events with treatment-control pairs
    logger.info("Loading Essay 2 events...")
    all_events = pd.read_sql("""
        SELECT TICKER, EVENT_ID, EVENT_DATE, IS_TREATMENT,
               TREATMENT_TICKER, CONTROL_TICKER
        FROM ESSAY2_CAR_PANEL
    """, conn)
    all_events['EVENT_DATE'] = pd.to_datetime(all_events['EVENT_DATE'])

    treatment_events = all_events[all_events['IS_TREATMENT'] == 1].copy()

    # Load multi-window CARs — join on TICKER+EVENT_DATE (EVENT_ID formats differ)
    mw = pd.read_sql("""
        SELECT TICKER, EVENT_DATE, WINDOW, CAR
        FROM ESSAY2_MULTI_WINDOW_PANEL
        WHERE IS_TREATMENT = 1
    """, conn)
    mw['EVENT_DATE'] = pd.to_datetime(mw['EVENT_DATE'])
    mw_wide = mw.pivot_table(index=['TICKER', 'EVENT_DATE'], columns='WINDOW',
                              values='CAR').reset_index()
    mw_wide.columns = ['TICKER', 'EVENT_DATE'] + [f'CAR_{int(c)}' for c in mw_wide.columns[2:]]

    treatment_events = treatment_events.merge(mw_wide, on=['TICKER', 'EVENT_DATE'], how='left')
    n_with_car = treatment_events[[c for c in treatment_events.columns if c.startswith('CAR_')]].notna().any(axis=1).sum()
    logger.info("Events with multi-window CARs: %d/%d", n_with_car, len(treatment_events))

    # Build pairs table
    pairs = treatment_events[['EVENT_ID', 'EVENT_DATE', 'TREATMENT_TICKER', 'CONTROL_TICKER']].copy()

    # 2. Get CIK mappings for BOTH treatment AND control tickers
    logger.info("Loading CIK mappings...")
    all_tickers = set(treatment_events['TICKER'].unique()) | set(pairs['CONTROL_TICKER'].unique())
    placeholders = ','.join([f"'{t}'" for t in all_tickers])
    cik_map = pd.read_sql(f"""
        SELECT DISTINCT TICKER, CIK
        FROM SEC_FUNDAMENTALS
        WHERE TICKER IN ({placeholders})
    """, conn)
    conn.close()

    tickers_ciks = dict(zip(cik_map['TICKER'], cik_map['CIK']))

    treat_missing = set(treatment_events['TICKER'].unique()) - set(tickers_ciks.keys())
    ctrl_missing = set(pairs['CONTROL_TICKER'].unique()) - set(tickers_ciks.keys())
    if treat_missing:
        logger.warning("No CIK for %d treatment tickers: %s", len(treat_missing), sorted(treat_missing))
    if ctrl_missing:
        logger.warning("No CIK for %d control tickers: %s", len(ctrl_missing), sorted(ctrl_missing))

    # Filter to tickers with CIKs
    treatment_events = treatment_events[treatment_events['TICKER'].isin(tickers_ciks.keys())]

    # Build control events df (same event dates, control ticker)
    ctrl_events_rows = []
    for _, row in pairs.iterrows():
        ctrl_ticker = row['CONTROL_TICKER']
        if ctrl_ticker in tickers_ciks:
            ctrl_events_rows.append({
                'TICKER': ctrl_ticker,
                'EVENT_ID': row['EVENT_ID'],
                'EVENT_DATE': row['EVENT_DATE'],
            })
    ctrl_events = pd.DataFrame(ctrl_events_rows)

    logger.info("Treatment: %d events (%d tickers), Control: %d events (%d tickers)",
                len(treatment_events), treatment_events['TICKER'].nunique(),
                len(ctrl_events), ctrl_events['TICKER'].nunique())

    # 3. Pull cash flow data from SEC EDGAR for ALL tickers
    logger.info("Pulling cash flow data from SEC EDGAR XBRL...")
    cashflow_df = pull_all_cashflow(tickers_ciks)
    logger.info("Retrieved %d filing records with cash flow data", len(cashflow_df))

    for col in ['CF_OPERATING', 'CF_INVESTING', 'CF_FINANCING']:
        if col in cashflow_df.columns:
            n = cashflow_df[col].notna().sum()
            logger.info("  %s: %d non-null values", col, n)

    # 4. Align treatment events to filings
    logger.info("Aligning treatment events to filings...")
    treat_aligned = align_events_to_filings(treatment_events, cashflow_df, windows=[10, 30, 60, 90])
    logger.info("Treatment aligned: %d event-filing pairs", len(treat_aligned))

    # 5. Align control events to filings (same event dates, control tickers)
    logger.info("Aligning control events to filings...")
    ctrl_aligned = align_events_to_filings(ctrl_events, cashflow_df, windows=[10, 30, 60, 90])
    logger.info("Control aligned: %d event-filing pairs", len(ctrl_aligned))

    if treat_aligned.empty:
        logger.error("No treatment alignments found.")
        return

    # 6. Winsorize percentage columns (5th/95th) to tame outliers
    logger.info("Winsorizing percentage columns at 5th/95th percentiles...")
    treat_aligned = winsorize_df(treat_aligned)
    ctrl_aligned = winsorize_df(ctrl_aligned)

    # 7. Run treatment-only analysis
    results = analyze_cashflow_changes(treat_aligned)

    # 8. Run matched-pair diff-in-diff (winsorized — inputs already winsorized,
    #    and diffs will be winsorized inside)
    if not ctrl_aligned.empty:
        mp_results = analyze_matched_pairs(treat_aligned, ctrl_aligned, pairs,
                                           winsorized=True)
        results.update(mp_results)

    # 9. Save outputs (CSV)
    output_dir = Path(__file__).parent / 'output'
    output_dir.mkdir(exist_ok=True)

    treat_aligned.to_csv(output_dir / 'essay2_cashflow_treatment.csv', index=False)
    ctrl_aligned.to_csv(output_dir / 'essay2_cashflow_control.csv', index=False)
    logger.info("Saved treatment & control aligned data")

    for name, df in results.items():
        if isinstance(df, pd.DataFrame) and not df.empty:
            df.to_csv(output_dir / f'essay2_cashflow_{name}.csv', index=False)
            logger.info("Saved %s to output/essay2_cashflow_%s.csv", name, name)

    # 10. Save to database
    logger.info("Saving results to database...")
    db_conn = sqlite3.connect(DB_PATH)

    db_tables = {
        'ESSAY2_CF_TREATMENT_ALIGNED': treat_aligned,
        'ESSAY2_CF_CONTROL_ALIGNED': ctrl_aligned,
        'ESSAY2_CF_SUMMARY': results.get('summary'),
        'ESSAY2_CF_CORRELATIONS': results.get('correlations'),
        'ESSAY2_CF_BUCKETS': results.get('buckets'),
        'ESSAY2_CF_CONCORDANCE': results.get('concordance'),
        'ESSAY2_CF_MATCHED_PAIRS': results.get('matched_pairs_w'),
        'ESSAY2_CF_MATCHED_PAIR_CORR': results.get('matched_pair_correlations_w'),
        'ESSAY2_CF_DIFF_DETAIL': results.get('diff_detail_w'),
    }

    for table_name, df in db_tables.items():
        if df is not None and isinstance(df, pd.DataFrame) and not df.empty:
            df.to_sql(table_name, db_conn, if_exists='replace', index=False)
            logger.info("  DB: %s (%d rows)", table_name, len(df))

    db_conn.close()
    logger.info("All results saved to database.")

    # Print final summary
    all_missing = treat_missing | ctrl_missing
    print(f"\n\n{'=' * 80}")
    print("  ANALYSIS COMPLETE (Winsorized at 5th/95th percentiles)")
    print(f"{'=' * 80}")
    print(f"  Treatment events:          {len(treatment_events)}")
    print(f"  Control events:            {len(ctrl_events)}")
    print(f"  Tickers with CIK:          {len(tickers_ciks)}")
    print(f"  Filing records pulled:      {len(cashflow_df)}")
    print(f"  Treatment alignments:       {len(treat_aligned)}")
    print(f"  Control alignments:         {len(ctrl_aligned)}")
    print(f"  Missing CIK (excluded):     {sorted(all_missing) if all_missing else 'None'}")
    print(f"\n  DB tables: {', '.join(db_tables.keys())}")
    print(f"  Output files in: {output_dir}/")
    print(f"{'=' * 80}\n")


if __name__ == '__main__':
    main()
