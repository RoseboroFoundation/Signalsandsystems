"""
Generate Excel workbook with Essay 2 Cash Flow Validation tables.
Reads from signals_systems.db and writes essay2_cashflow_results.xlsx.
"""
import sys
import os
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import sqlite3
import pandas as pd
import numpy as np
from pathlib import Path
from openpyxl import Workbook
from openpyxl.styles import Font, Alignment, Border, Side, PatternFill, numbers
from openpyxl.chart import BarChart, LineChart, Reference
from openpyxl.chart.series import DataPoint
from openpyxl.chart.label import DataLabelList

# ── Style constants ──────────────────────────────────────────────────────────

HEADER_FONT = Font(bold=True, size=11)
HEADER_FILL = PatternFill(start_color="4472C4", end_color="4472C4", fill_type="solid")
HEADER_FONT_WHITE = Font(bold=True, size=11, color="FFFFFF")
TITLE_FONT = Font(bold=True, size=14)
SUBTITLE_FONT = Font(bold=True, size=12, italic=True)
NOTE_FONT = Font(italic=True, size=9, color="666666")
SIG_FILL_1 = PatternFill(start_color="FFF2CC", end_color="FFF2CC", fill_type="solid")  # *
SIG_FILL_5 = PatternFill(start_color="FFE699", end_color="FFE699", fill_type="solid")  # **
SIG_FILL_10 = PatternFill(start_color="FFD966", end_color="FFD966", fill_type="solid") # ***
WORSE_FILL = PatternFill(start_color="F4CCCC", end_color="F4CCCC", fill_type="solid")
BETTER_FILL = PatternFill(start_color="D9EAD3", end_color="D9EAD3", fill_type="solid")
THIN_BORDER = Border(bottom=Side(style='thin', color='CCCCCC'))
NUM_FMT_4 = '0.0000'
NUM_FMT_2 = '0.00'
PCT_FMT = '0.00%'


def write_df_to_sheet(ws, df, start_row=1, start_col=1, title=None, subtitle=None, note=None):
    """Write a DataFrame to a worksheet with formatted headers."""
    row = start_row

    if title:
        ws.cell(row=row, column=start_col, value=title).font = TITLE_FONT
        row += 1
    if subtitle:
        ws.cell(row=row, column=start_col, value=subtitle).font = SUBTITLE_FONT
        row += 1
    if title or subtitle:
        row += 1

    if df.empty:
        ws.cell(row=row, column=start_col, value="No data available")
        return row + 1

    # Headers
    for c_idx, col_name in enumerate(df.columns, start_col):
        cell = ws.cell(row=row, column=c_idx, value=str(col_name))
        cell.font = HEADER_FONT_WHITE
        cell.fill = HEADER_FILL
        cell.alignment = Alignment(horizontal='center', wrap_text=True)

    header_row = row
    row += 1

    # Data
    for r_idx, (_, data_row) in enumerate(df.iterrows()):
        for c_idx, (col_name, value) in enumerate(data_row.items(), start_col):
            cell = ws.cell(row=row + r_idx, column=c_idx)
            if pd.isna(value):
                cell.value = ""
            elif isinstance(value, (np.floating, float)):
                cell.value = float(value)
                col_str = str(col_name).upper()
                if 'P_VALUE' in col_str or 'P_' in col_str or 'WILCOXON' in col_str:
                    cell.number_format = NUM_FMT_4
                elif 'PCT' in col_str or 'MEAN_DIFF' in col_str or 'MEDIAN_DIFF' in col_str or 'CHG' in col_str:
                    cell.number_format = PCT_FMT
                elif 'CAR' in col_str or 'PEARSON' in col_str or 'SPEARMAN' in col_str:
                    cell.number_format = NUM_FMT_4
                else:
                    cell.number_format = NUM_FMT_2
            elif isinstance(value, (np.integer, int)):
                cell.value = int(value)
            else:
                cell.value = str(value)
            cell.border = THIN_BORDER

    end_row = row + len(df)

    # Auto-width
    for c_idx, col_name in enumerate(df.columns, start_col):
        max_len = len(str(col_name))
        for r in range(row, end_row):
            val = ws.cell(row=r, column=c_idx).value
            if val is not None:
                max_len = max(max_len, len(str(val)[:30]))
        ws.column_dimensions[ws.cell(row=1, column=c_idx).column_letter].width = min(max_len + 4, 25)

    if note:
        ws.cell(row=end_row + 1, column=start_col, value=note).font = NOTE_FONT

    return end_row + 2


def add_significance(df, p_col='P_VALUE'):
    """Add SIG column."""
    if p_col not in df.columns:
        return df
    df = df.copy()
    def _sig(p):
        if pd.isna(p): return ''
        if p < 0.01: return '***'
        if p < 0.05: return '**'
        if p < 0.10: return '*'
        return ''
    df['SIG'] = df[p_col].apply(_sig)
    return df


def highlight_sig_rows(ws, df, start_data_row, p_col_idx, start_col=1, n_cols=None):
    """Highlight rows based on p-value significance."""
    if n_cols is None:
        n_cols = len(df.columns)
    for r_idx, (_, row) in enumerate(df.iterrows()):
        p = row.iloc[p_col_idx - start_col] if p_col_idx - start_col < len(row) else None
        if pd.notna(p):
            if p < 0.01:
                fill = SIG_FILL_10
            elif p < 0.05:
                fill = SIG_FILL_5
            elif p < 0.10:
                fill = SIG_FILL_1
            else:
                continue
            for c in range(start_col, start_col + n_cols):
                ws.cell(row=start_data_row + r_idx, column=c).fill = fill


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    DB_PATH = Path(__file__).parent / 'data' / 'signals_systems.db'
    conn = sqlite3.connect(DB_PATH)

    wb = Workbook()
    wb.remove(wb.active)

    # ════════════════════════════════════════════════════════════════════
    # Sheet 1: Matched-Pair Summary (THE KEY TABLE)
    # ════════════════════════════════════════════════════════════════════
    print("  Building Sheet 1: Matched-Pair Summary...")
    mp = pd.read_sql("SELECT * FROM ESSAY2_CF_MATCHED_PAIRS", conn)
    ws = wb.create_sheet("T1 - Matched Pairs")

    if not mp.empty:
        display = add_significance(mp.rename(columns={
            'CHANGE_TYPE': 'Change Type', 'WINDOW': 'Window (Days)',
            'METRIC': 'Cash Flow Metric', 'N_PAIRS': 'N Pairs',
            'MEAN_DIFF': 'Mean Diff', 'MEDIAN_DIFF': 'Median Diff',
            'T_STAT': 't-Stat', 'P_VALUE': 'p-Value',
            'WILCOXON_P': 'Wilcoxon p', 'PCT_TREATMENT_WORSE': '% Treat Worse',
        }), 'p-Value')
        write_df_to_sheet(ws, display,
            title="Table CF-1: Matched-Pair Cash Flow Diff-in-Diff",
            subtitle="Treatment CF Change minus Control CF Change (winsorized 5/95)",
            note="Negative diff = treatment firm deteriorated more than control. *, **, *** = p < 0.10, 0.05, 0.01")

    # ════════════════════════════════════════════════════════════════════
    # Sheet 2: Matched-Pair Correlations
    # ════════════════════════════════════════════════════════════════════
    print("  Building Sheet 2: Matched-Pair Correlations...")
    mp_corr = pd.read_sql("SELECT * FROM ESSAY2_CF_MATCHED_PAIR_CORR", conn)
    ws = wb.create_sheet("T2 - CAR-CF Correlations")

    if not mp_corr.empty:
        display = mp_corr.rename(columns={
            'CHANGE_TYPE': 'Change Type', 'WINDOW': 'Window (Days)',
            'METRIC': 'Cash Flow Metric', 'N': 'N',
            'PEARSON_R': 'Pearson r', 'PEARSON_P': 'Pearson p',
            'SPEARMAN_RHO': 'Spearman rho', 'SPEARMAN_P': 'Spearman p',
        })
        display = add_significance(display, 'Pearson p')
        write_df_to_sheet(ws, display,
            title="Table CF-2: CAR vs Cash Flow Diff Correlations",
            subtitle="Does worse stock reaction predict larger CF underperformance vs control?",
            note="Positive r = worse CAR associated with worse CF diff (expected direction for sequential)")

    # ════════════════════════════════════════════════════════════════════
    # Sheet 3: Treatment-Only Summary Stats
    # ════════════════════════════════════════════════════════════════════
    print("  Building Sheet 3: Treatment Summary...")
    summary = pd.read_sql("SELECT * FROM ESSAY2_CF_SUMMARY", conn)
    ws = wb.create_sheet("T3 - Treatment Summary")

    if not summary.empty:
        display = add_significance(summary.rename(columns={
            'CHANGE_TYPE': 'Change Type', 'WINDOW': 'Window (Days)',
            'METRIC': 'Cash Flow Metric', 'N': 'N',
            'MEAN_PCT_CHG': 'Mean % Change', 'MEDIAN_PCT_CHG': 'Median % Change',
            'T_STAT': 't-Stat', 'P_VALUE': 'p-Value',
            'WILCOXON_P': 'Wilcoxon p', 'PCT_DECLINING': '% Declining',
            'N_DECLINING': 'N Declining',
        }), 'p-Value')
        write_df_to_sheet(ws, display,
            title="Table CF-3: Treatment Firm Cash Flow Changes (Winsorized)",
            subtitle="Post-event filing cash flow vs baseline, by window",
            note="YoY = same quarter prior year comparison. Sequential = last pre-event filing comparison.")

    # ════════════════════════════════════════════════════════════════════
    # Sheet 4: CAR Severity Terciles
    # ════════════════════════════════════════════════════════════════════
    print("  Building Sheet 4: CAR Terciles...")
    buckets = pd.read_sql("SELECT * FROM ESSAY2_CF_BUCKETS", conn)
    ws = wb.create_sheet("T4 - CAR Terciles")

    if not buckets.empty:
        display = buckets.rename(columns={
            'CHANGE_TYPE': 'Change Type', 'WINDOW': 'Window (Days)',
            'CAR_TERCILE': 'CAR Tercile', 'N': 'N',
            'MEAN_CAR': 'Mean CAR', 'MEAN_OCF_CHG': 'Mean OCF Change',
            'MEAN_FCF_CHG': 'Mean FCF Change', 'MEAN_REV_CHG': 'Mean Rev Change',
        })
        write_df_to_sheet(ws, display,
            title="Table CF-4: Cash Flow Outcomes by CAR Severity Tercile",
            subtitle="Worst/Middle/Best CARs → corresponding cash flow changes",
            note="YoY changes shown. Worst tercile = most negative CARs.")

    # ════════════════════════════════════════════════════════════════════
    # Sheet 5: Sign Concordance
    # ════════════════════════════════════════════════════════════════════
    print("  Building Sheet 5: Concordance...")
    conc = pd.read_sql("SELECT * FROM ESSAY2_CF_CONCORDANCE", conn)
    ws = wb.create_sheet("T5 - Concordance")

    if not conc.empty:
        display = conc.rename(columns={
            'CHANGE_TYPE': 'Change Type', 'WINDOW': 'Window (Days)',
            'METRIC': 'Cash Flow Metric', 'N_NEG_CAR': 'N Neg-CAR Events',
            'N_CONCORDANT': 'N Also Declining CF', 'HIT_RATE_PCT': 'Hit Rate %',
        })
        write_df_to_sheet(ws, display,
            title="Table CF-5: Sign Concordance",
            subtitle="% of negative-CAR events that also show declining cash flow",
            note="Hit rate > 50% indicates concordance between market reaction and CF deterioration.")

    # ════════════════════════════════════════════════════════════════════
    # Sheet 6: Event-Level Diff Detail
    # ════════════════════════════════════════════════════════════════════
    print("  Building Sheet 6: Event Detail...")
    detail = pd.read_sql("SELECT * FROM ESSAY2_CF_DIFF_DETAIL", conn)
    ws = wb.create_sheet("T6 - Event Detail")

    if not detail.empty:
        # Select key columns for readability
        keep = ['EVENT_ID', 'EVENT_DATE', 'TREATMENT', 'CONTROL', 'WINDOW_DAYS',
                'CAR_TREATMENT']
        for metric in ['CF_OPERATING', 'FREE_CASH_FLOW', 'REVENUE', 'NET_INCOME']:
            for suffix in ['_YOY_TREAT', '_YOY_CTRL', '_YOY_DIFF',
                           '_SEQ_TREAT', '_SEQ_CTRL', '_SEQ_DIFF']:
                col = f'{metric}{suffix}'
                if col in detail.columns:
                    keep.append(col)
        keep = [c for c in keep if c in detail.columns]
        display = detail[keep].copy()
        display = display.sort_values(['WINDOW_DAYS', 'EVENT_DATE'])
        write_df_to_sheet(ws, display,
            title="Table CF-6: Event-Level Matched-Pair Cash Flow Diffs",
            subtitle="Treatment vs control CF changes per event (winsorized 5/95)")

    # ════════════════════════════════════════════════════════════════════
    # Sheet 7: Treatment Aligned (raw data)
    # ════════════════════════════════════════════════════════════════════
    print("  Building Sheet 7: Treatment Aligned...")
    treat = pd.read_sql("SELECT * FROM ESSAY2_CF_TREATMENT_ALIGNED", conn)
    ws = wb.create_sheet("T7 - Treatment Aligned")

    if not treat.empty:
        write_df_to_sheet(ws, treat,
            title="Table CF-7: Treatment Event-Filing Aligned Data",
            subtitle="Cash flow metrics for treatment firms aligned to event windows")

    # ════════════════════════════════════════════════════════════════════
    # Sheet 8: Control Aligned (raw data)
    # ════════════════════════════════════════════════════════════════════
    print("  Building Sheet 8: Control Aligned...")
    ctrl = pd.read_sql("SELECT * FROM ESSAY2_CF_CONTROL_ALIGNED", conn)
    ws = wb.create_sheet("T8 - Control Aligned")

    if not ctrl.empty:
        write_df_to_sheet(ws, ctrl,
            title="Table CF-8: Control Event-Filing Aligned Data",
            subtitle="Cash flow metrics for control firms aligned to event windows")

    # ════════════════════════════════════════════════════════════════════
    # Sheet 9: Correlations (treatment-only)
    # ════════════════════════════════════════════════════════════════════
    print("  Building Sheet 9: Treatment Correlations...")
    corr = pd.read_sql("SELECT * FROM ESSAY2_CF_CORRELATIONS", conn)
    ws = wb.create_sheet("T9 - Treatment Correlations")

    if not corr.empty:
        display = add_significance(corr.rename(columns={
            'CHANGE_TYPE': 'Change Type', 'WINDOW': 'Window (Days)',
            'METRIC': 'Cash Flow Metric', 'N': 'N',
            'PEARSON_R': 'Pearson r', 'PEARSON_P': 'Pearson p',
            'SPEARMAN_RHO': 'Spearman rho', 'SPEARMAN_P': 'Spearman p',
        }), 'Pearson p')
        write_df_to_sheet(ws, display,
            title="Table CF-9: Treatment CAR vs Cash Flow Correlations",
            subtitle="Does worse stock reaction predict worse cash flow for the firm itself?")

    conn.close()

    # Save
    out_path = Path(__file__).parent / 'essay2_cashflow_results.xlsx'
    wb.save(str(out_path))
    print(f"\n  Saved: {out_path}")
    print(f"  Sheets: {len(wb.sheetnames)}")
    for name in wb.sheetnames:
        print(f"    - {name}")


if __name__ == '__main__':
    main()
