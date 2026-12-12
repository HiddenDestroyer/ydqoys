"""Point-in-time accounting helpers and JKP133 accounting characteristics."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd

INCOME_FIELDS = {
    "revenue": "sales_ytd",
    "total_revenue": "total_sales_ytd",
    "oper_cost": "cogs_ytd",
    "total_cogs": "total_cogs_ytd",
    "sell_exp": "sell_exp_ytd",
    "admin_exp": "admin_exp_ytd",
    "fin_exp": "fin_exp_ytd",
    "operate_profit": "operate_profit_ytd",
    "total_profit": "pretax_income_ytd",
    "income_tax": "income_tax_ytd",
    "n_income": "nix_ytd",
    "n_income_attr_p": "ni_ytd",
    "ebit": "ebit_ytd",
    "ebitda": "ebitda_ytd",
    "rd_exp": "rd_ytd",
    "fin_exp_int_exp": "interest_expense_ytd",
}

BALANCE_FIELDS = {
    "money_cap": "money_cap",
    "trad_asset": "short_term_investments",
    "accounts_receiv": "receivables",
    "inventories": "inventory",
    "total_cur_assets": "current_assets",
    "fa_avail_for_sale": "available_for_sale",
    "htm_invest": "held_to_maturity",
    "lt_eqt_invest": "long_term_equity_investment",
    "debt_invest": "debt_investment",
    "oth_debt_invest": "other_debt_investment",
    "fix_assets": "net_ppe",
    "fix_assets_total": "net_ppe_total",
    "intan_assets": "intangibles",
    "oth_assets": "other_assets",
    "oth_cur_assets": "other_current_assets",
    "oth_nca": "other_noncurrent_assets",
    "total_assets": "total_assets",
    "st_borr": "short_term_borrowing",
    "lt_borr": "long_term_borrowing",
    "st_bonds_payable": "short_term_bonds",
    "bond_payable": "bonds_payable",
    "non_cur_liab_due_1y": "current_long_term_debt",
    "total_cur_liab": "current_liabilities",
    "oth_cur_liab": "other_current_liabilities",
    "oth_ncl": "other_noncurrent_liabilities",
    "oth_liab": "other_liabilities",
    "total_liab": "total_liabilities",
    "minority_int": "minority_interest",
    "oth_eqt_tools_p_shr": "preferred_stock",
    "total_hldr_eqy_exc_min_int": "shareholders_equity",
    "undistr_porfit": "retained_earnings",
    "surplus_rese": "surplus_reserve",
}

CASHFLOW_FIELDS = {
    "n_cashflow_act": "operating_cash_flow_ytd",
    "c_pay_acq_const_fiolta": "capex_ytd",
    "free_cashflow": "reported_free_cash_flow_ytd",
    "c_recp_cap_contrib": "equity_issuance_ytd",
    "c_recp_borrow": "debt_borrowing_ytd",
    "proc_issue_bonds": "bond_issuance_ytd",
    "c_prepay_amt_borr": "debt_repayment_ytd",
    "depr_fa_coga_dpba": "depreciation_ytd",
    "amort_intang_assets": "intangible_amortization_ytd",
    "lt_amort_deferred_exp": "deferred_amortization_ytd",
}


def safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """Divide while rejecting zero and non-finite denominators."""
    result = numerator.astype(float).div(denominator.astype(float))
    return result.where(denominator.ne(0) & np.isfinite(result))


def positive_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """Divide only where the frozen JKP definition requires a positive base."""
    return safe_divide(numerator, denominator).where(denominator.gt(0))


def _fiscal_period_lag(
    frame: pd.DataFrame, values: pd.Series, months: int
) -> pd.Series:
    """Return an exact same-security fiscal-period lag without monthly proxies.

    The PIT panel repeats the latest public filing across calendar months.  A
    plain ``shift(12)`` therefore lags the signal month, not the fiscal period.
    This lookup first reduces the panel to one value per reported fiscal period
    and then matches the exact period ``months`` earlier.
    """
    if months <= 0:
        raise ValueError("months must be positive")
    observations = pd.DataFrame(
        {
            "ts_code": frame["ts_code"].to_numpy(),
            "end_date": pd.to_datetime(frame["end_date"]).to_numpy(),
            "value": pd.to_numeric(values, errors="coerce").to_numpy(),
        }
    ).dropna(subset=["end_date"])
    observations = observations.drop_duplicates(["ts_code", "end_date"], keep="last")
    observations["lookup_period"] = observations["end_date"].dt.to_period("M") + months
    lookup = observations.set_index(["ts_code", "lookup_period"])["value"]
    keys = pd.MultiIndex.from_arrays(
        [frame["ts_code"], pd.to_datetime(frame["end_date"]).dt.to_period("M")],
        names=["ts_code", "lookup_period"],
    )
    return pd.Series(lookup.reindex(keys).to_numpy(), index=frame.index, dtype=float)


def _first_public_version(path: Path, fields: dict[str, str]) -> pd.DataFrame:
    available = pd.read_parquet(path)
    selected = [
        "ts_code",
        "end_date",
        "availability_date",
        "pit_version_quality",
        *[column for column in fields if column in available.columns],
    ]
    frame = available[selected].copy()
    frame = frame.loc[
        frame["ts_code"].astype("string").str.fullmatch(r"\d{6}\.(?:SH|SZ)", na=False)
    ]
    frame = frame.sort_values(
        ["ts_code", "end_date", "availability_date", "pit_version_quality"],
        kind="stable",
    ).drop_duplicates(["ts_code", "end_date"], keep="first")
    frame = frame.rename(columns=fields)
    return frame


def build_first_public_reports(processed_root: Path) -> pd.DataFrame:
    """Combine the first available consolidated statement for each fiscal period."""
    root = processed_root / "financial" / "pit_statements"
    endpoints = [
        (
            "income",
            _first_public_version(
                root / "endpoint=income_vip" / "data.parquet", INCOME_FIELDS
            ),
        ),
        (
            "balance",
            _first_public_version(
                root / "endpoint=balancesheet_vip" / "data.parquet", BALANCE_FIELDS
            ),
        ),
        (
            "cashflow",
            _first_public_version(
                root / "endpoint=cashflow_vip" / "data.parquet", CASHFLOW_FIELDS
            ),
        ),
    ]
    merged: pd.DataFrame | None = None
    quality_columns: list[str] = []
    availability_columns: list[str] = []
    for label, endpoint in endpoints:
        endpoint = endpoint.rename(
            columns={
                "availability_date": f"availability_date_{label}",
                "pit_version_quality": f"pit_version_quality_{label}",
            }
        )
        quality_columns.append(f"pit_version_quality_{label}")
        availability_columns.append(f"availability_date_{label}")
        if merged is None:
            merged = endpoint
        else:
            merged = merged.merge(
                endpoint,
                on=["ts_code", "end_date"],
                how="outer",
                validate="one_to_one",
            )
    if merged is None:
        raise ValueError("No financial statement endpoints were available.")
    merged["availability_date"] = merged[availability_columns].max(axis=1)
    merged["pit_version_quality"] = np.where(
        merged[quality_columns].eq("updated_only").any(axis=1),
        "contains_updated_only_endpoint",
        "all_original_flag",
    )
    merged = merged.drop(columns=availability_columns + quality_columns)
    merged = merged.loc[merged["availability_date"].notna()].copy()
    merged = merged.sort_values(["ts_code", "end_date"], kind="stable")
    merged["fiscal_year"] = merged["end_date"].dt.year
    merged["fiscal_quarter"] = merged["end_date"].dt.quarter
    merged = _standardize_flows(merged)
    merged = _add_report_level_quarter_characteristics(merged)
    # Persist annual-only characteristics on every subsequently available
    # report row.  Computing them after the monthly as-of join can lose a Q4
    # filing when the Q1 filing is published on the same day.
    annual_input = merged.copy()
    annual_input["month_end"] = annual_input["availability_date"]
    annual_metrics = _annual_characteristics_to_monthly(annual_input)
    for code in ("ni_ar1", "ni_ivol", "earnings_variability"):
        merged[f"annual_{code}"] = annual_metrics[code]
    return merged


def _standardize_flows(frame: pd.DataFrame) -> pd.DataFrame:
    source_map = {
        "sales": ("sales_ytd", "total_sales_ytd"),
        "total_sales": ("total_sales_ytd", "sales_ytd"),
        "cogs": ("cogs_ytd", "total_cogs_ytd"),
        "total_cogs": ("total_cogs_ytd", "cogs_ytd"),
        "sell_exp": ("sell_exp_ytd",),
        "admin_exp": ("admin_exp_ytd",),
        "fin_exp": ("fin_exp_ytd",),
        "operate_profit_reported": ("operate_profit_ytd",),
        "pretax_income": ("pretax_income_ytd",),
        "income_tax": ("income_tax_ytd",),
        "nix": ("nix_ytd", "ni_ytd"),
        "ni": ("ni_ytd", "nix_ytd"),
        "ebit": ("ebit_ytd", "operate_profit_ytd"),
        "ebitda": ("ebitda_ytd", "ebit_ytd", "operate_profit_ytd"),
        "rd": ("rd_ytd",),
        "interest_expense": ("interest_expense_ytd", "fin_exp_ytd"),
        "operating_cash_flow": ("operating_cash_flow_ytd",),
        "capex": ("capex_ytd",),
        "reported_free_cash_flow": ("reported_free_cash_flow_ytd",),
        "equity_issuance": ("equity_issuance_ytd",),
        "debt_borrowing": ("debt_borrowing_ytd",),
        "bond_issuance": ("bond_issuance_ytd",),
        "debt_repayment": ("debt_repayment_ytd",),
        "depreciation": ("depreciation_ytd",),
        "intangible_amortization": ("intangible_amortization_ytd",),
        "deferred_amortization": ("deferred_amortization_ytd",),
    }
    for base, candidates in source_map.items():
        values = pd.Series(np.nan, index=frame.index, dtype=float)
        for candidate in candidates:
            if candidate in frame:
                values = values.fillna(pd.to_numeric(frame[candidate], errors="coerce"))
        # Tushare leaves c_recp_cap_contrib null when no equity financing cash
        # flow occurred.  Within an otherwise present filing that is a
        # structural zero, not an unknown value.
        if base == "equity_issuance":
            values = values.fillna(0.0)
        previous_values = _fiscal_period_lag(frame, values, 3)
        previous_year = _fiscal_period_lag(frame, frame["fiscal_year"].astype(float), 3)
        same_year = previous_year.eq(frame["fiscal_year"])
        # A non-Q1 YTD filing is not a single-quarter observation unless the
        # immediately preceding fiscal quarter is present.  Never subtract a
        # stale or non-contiguous report as a proxy.
        quarter = values.where(
            frame["fiscal_quarter"].eq(1),
            (values - previous_values).where(same_year),
        )
        frame[f"q_{base}"] = quarter
        q_lags = [quarter]
        q_lags.extend(_fiscal_period_lag(frame, quarter, lag) for lag in (3, 6, 9))
        frame[f"ttm_{base}"] = pd.concat(q_lags, axis=1).sum(axis=1, min_count=4)
    # Depreciation is commonly disclosed only in the annual cash-flow
    # statement in the supplied A-share archive, so a four-quarter sum is
    # usually unavailable.  KZ and O-score are annual accounting definitions:
    # carry the most recently published fiscal-year depreciation forward PIT,
    # while preferring an exact TTM value where one exists downstream.
    annual_depreciation = _sum_columns(
        frame,
        (
            "depreciation_ytd",
            "intangible_amortization_ytd",
            "deferred_amortization_ytd",
        ),
    ).where(frame["fiscal_quarter"].eq(4))
    frame["annual_depreciation"] = annual_depreciation.groupby(
        frame["ts_code"], sort=False
    ).ffill()
    return frame


def _consecutive_increases(
    current: pd.Series, lagged: pd.Series, cap: int = 8
) -> pd.Series:
    result = pd.Series(np.nan, index=current.index, dtype=float)
    valid = current.notna() & lagged.notna()
    streak = 0
    valid_history = valid.rolling(cap, min_periods=cap).sum().eq(cap)
    for position, index in enumerate(current.index):
        if not valid.iloc[position]:
            streak = 0
            continue
        if current.iloc[position] > lagged.iloc[position]:
            streak = min(streak + 1, cap)
        else:
            streak = 0
        if valid_history.iloc[position]:
            result.loc[index] = streak
    return result


def _add_report_level_quarter_characteristics(frame: pd.DataFrame) -> pd.DataFrame:
    for base in ("ni", "sales"):
        quarterly = frame[f"q_{base}"]
        lag4 = _fiscal_period_lag(frame, quarterly, 12)
        difference = quarterly - lag4
        prior_changes = [
            _fiscal_period_lag(frame, difference, lag) for lag in range(3, 27, 3)
        ]
        prior = pd.concat(prior_changes, axis=1)
        prior_mean = prior.mean(axis=1, skipna=True).where(
            prior.notna().sum(axis=1).ge(6)
        )
        prior_std = prior.std(axis=1, ddof=1, skipna=True).where(
            prior.notna().sum(axis=1).ge(6)
        )
        frame[f"{base}q_su"] = safe_divide(difference - prior_mean, prior_std)
    ni_lag4 = _fiscal_period_lag(frame, frame["q_ni"], 12)
    frame["ni_inc8q"] = (
        frame.groupby("ts_code", sort=False, group_keys=False)
        .apply(
            lambda group: _consecutive_increases(
                group["q_ni"], ni_lag4.loc[group.index]
            ),
            include_groups=False,
        )
        .reset_index(level=0, drop=True)
        .reindex(frame.index)
    )
    q_margin = positive_divide(frame["q_operating_cash_flow"], frame["q_sales"])
    margin_history = pd.concat(
        [q_margin]
        + [_fiscal_period_lag(frame, q_margin, lag) for lag in range(3, 48, 3)],
        axis=1,
    )
    frame["ocfq_saleq_std"] = margin_history.std(axis=1, ddof=1, skipna=True).where(
        margin_history.notna().sum(axis=1).ge(8)
    )
    return frame


def asof_reports_to_monthly(
    monthly: pd.DataFrame, reports: pd.DataFrame
) -> pd.DataFrame:
    """Attach reports available by the after-close signal without look-ahead.

    Raw statement archives contain announcement dates but no release times.  A
    date-only record announced on the signal day is therefore effective from
    the next day, while an explicitly timestamped record is usable at or after
    its timestamp.
    """
    left = monthly.copy()
    right = reports.copy()
    signal = pd.to_datetime(left["month_end"], errors="coerce")
    date_only_signal = signal.eq(signal.dt.normalize())
    left["_signal_cutoff"] = signal.where(
        ~date_only_signal, signal.dt.normalize() + pd.Timedelta(15, unit="h")
    )
    available = pd.to_datetime(right["availability_date"], errors="coerce")
    date_only_available = available.eq(available.dt.normalize())
    right["_available_from"] = available.where(
        ~date_only_available,
        available.dt.normalize() + pd.Timedelta(1, unit="D"),
    )
    left = left.sort_values(["_signal_cutoff", "ts_code"], kind="stable")
    right = right.sort_values(["_available_from", "ts_code"], kind="stable")
    result = pd.merge_asof(
        left,
        right,
        left_on="_signal_cutoff",
        right_on="_available_from",
        by="ts_code",
        direction="backward",
        allow_exact_matches=True,
    )
    result = result.drop(columns=["_signal_cutoff", "_available_from"])
    return result.sort_values(["ts_code", "month_end"], kind="stable").reset_index(
        drop=True
    )


def _sum_columns(frame: pd.DataFrame, names: Iterable[str]) -> pd.Series:
    existing = [name for name in names if name in frame]
    if not existing:
        return pd.Series(np.nan, index=frame.index, dtype=float)
    return frame[existing].sum(axis=1, min_count=1)


def add_accounting_helpers(frame: pd.DataFrame) -> pd.DataFrame:
    """Add the JKP helper variables used by accounting characteristics."""
    frame = frame.copy()
    frame["at"] = frame["total_assets"]
    frame["ca"] = frame["current_assets"]
    frame["cl"] = frame["current_liabilities"]
    frame["lt"] = frame["total_liabilities"]
    frame["cash"] = _sum_columns(frame, ("money_cap", "short_term_investments"))
    frame["ppe_net"] = frame["net_ppe_total"].fillna(frame["net_ppe"])
    frame["preferred"] = frame["preferred_stock"].fillna(0)
    frame["be"] = frame["shareholders_equity"] - frame["preferred"]
    frame["be_positive"] = frame["be"].where(frame["be"].gt(0))
    frame["debt"] = _sum_columns(
        frame,
        (
            "short_term_borrowing",
            "long_term_borrowing",
            "short_term_bonds",
            "bonds_payable",
            "current_long_term_debt",
        ),
    )
    frame["net_debt"] = frame["debt"] - frame["cash"]
    frame["lti"] = _sum_columns(
        frame,
        (
            "available_for_sale",
            "held_to_maturity",
            "long_term_equity_investment",
            "debt_investment",
            "other_debt_investment",
        ),
    )
    # An absent trading-financial-asset line within a present balance sheet is
    # a structural zero. Missing reports still remain missing through the
    # total-assets denominator used by the characteristic.
    frame["sti"] = frame["short_term_investments"].fillna(0)
    frame["coa"] = frame["ca"] - frame["cash"]
    frame["col"] = frame["cl"] - _sum_columns(
        frame,
        ("short_term_borrowing", "short_term_bonds", "current_long_term_debt"),
    )
    frame["cowc"] = frame["coa"] - frame["col"]
    frame["ncoa"] = frame["at"] - frame["ca"] - frame["lti"]
    frame["ncol"] = frame["lt"] - frame["cl"] - frame["long_term_borrowing"].fillna(0)
    frame["nncoa"] = frame["ncoa"] - frame["ncol"]
    frame["fna"] = frame["sti"].fillna(0) + frame["lti"].fillna(0)
    frame["fnl"] = frame["debt"] + frame["preferred"]
    frame["nfna"] = frame["fna"] - frame["fnl"]
    operating_assets = frame["at"] - frame["cash"].fillna(0) - frame["fna"].fillna(0)
    operating_liabilities = frame["lt"] - frame["debt"].fillna(0)
    frame["noa"] = operating_assets - operating_liabilities
    other_assets = _sum_columns(
        frame, ("other_assets", "other_current_assets", "other_noncurrent_assets")
    )
    other_liabilities = _sum_columns(
        frame,
        (
            "other_liabilities",
            "other_current_liabilities",
            "other_noncurrent_liabilities",
        ),
    )
    frame["depreciation"] = _sum_columns(
        frame,
        (
            "ttm_depreciation",
            "ttm_intangible_amortization",
            "ttm_deferred_amortization",
        ),
    ).fillna(frame["annual_depreciation"])
    frame["lnoa"] = (
        frame["ppe_net"].fillna(0)
        + frame["intangibles"].fillna(0)
        + other_assets.fillna(0)
        - other_liabilities.fillna(0)
        + frame["depreciation"].fillna(0)
    )
    frame["sales"] = frame["ttm_sales"].fillna(frame["ttm_total_sales"])
    frame["cogs"] = frame["ttm_cogs"].fillna(frame["ttm_total_cogs"])
    frame["gp"] = frame["sales"] - frame["cogs"]
    frame["sga"] = _sum_columns(frame, ("ttm_sell_exp", "ttm_admin_exp"))
    frame["ni"] = frame["ttm_ni"]
    frame["nix"] = frame["ttm_nix"].fillna(frame["ttm_ni"])
    frame["ebit"] = frame["ttm_ebit"]
    frame["ebitda"] = frame["ttm_ebitda"].fillna(frame["ttm_ebit"])
    # Missing R&D is unknown under the frozen A-share mapping policy.  It may
    # not be silently converted to zero.
    frame["rd"] = frame["ttm_rd"]
    frame["ocf"] = frame["ttm_operating_cash_flow"]
    frame["capex"] = frame["ttm_capex"]
    frame["fcf"] = frame["ocf"] - frame["capex"]
    frame["op"] = frame["ebitda"] + frame["rd"]
    frame["ope"] = frame["ebitda"] - frame["ttm_interest_expense"]
    frame["me"] = frame["market_equity_cny"]
    fiscal_me = frame.get(
        "fiscal_market_equity_cny",
        pd.Series(np.nan, index=frame.index, dtype=float),
    )
    frame["mat"] = frame["at"] - frame["be"] + fiscal_me
    frame["bev"] = (
        frame["net_debt"] + frame["be"] + frame["minority_interest"].fillna(0)
    )
    frame["mev"] = frame["me"] + frame["net_debt"]
    frame["aliq"] = (
        frame["cash"]
        + 0.75 * frame["coa"]
        + 0.5 * (frame["at"] - frame["ca"] - frame["intangibles"].fillna(0))
    )
    lagged_columns: dict[str, pd.Series] = {}
    for lag in (12, 24, 36, 48, 60):
        for column in (
            "at",
            "ca",
            "cl",
            "be",
            "mat",
            "debt",
            "sales",
            "gp",
            "sga",
            "inventory",
            "receivables",
            "capex",
            "coa",
            "col",
            "cowc",
            "fnl",
            "lnoa",
            "lti",
            "ncoa",
            "ncol",
            "nncoa",
            "nfna",
            "noa",
            "ni",
            "nix",
            "ocf",
            "rd",
            "sti",
            "income_tax",
        ):
            source = "ttm_income_tax" if column == "income_tax" else column
            lagged_columns[f"{column}_l{lag}"] = _fiscal_period_lag(
                frame, frame[source], lag
            )
    frame = pd.concat([frame, pd.DataFrame(lagged_columns, index=frame.index)], axis=1)
    # Reported cash flow is preferred.  If it is unavailable, use the exact
    # JKP balance-sheet reconstruction, which itself requires a one-year fiscal
    # lag.  Missing inputs remain missing.
    balance_sheet_oacc = (
        frame["cowc"] - frame["cowc_l12"] + frame["nncoa"] - frame["nncoa_l12"]
    )
    frame["oacc"] = (frame["ni"] - frame["ocf"]).fillna(balance_sheet_oacc)
    frame["cop"] = frame["ebitda"] + frame["rd"] - frame["oacc"]
    frame["delta_nfna"] = frame["nfna"] - frame["nfna_l12"]
    frame["tacc"] = frame["oacc"] + frame["delta_nfna"]
    return frame


def _annual_characteristics_to_monthly(frame: pd.DataFrame) -> pd.DataFrame:
    """Compute annual-only earnings statistics, then carry them forward PIT.

    JKP's earnings persistence and variability definitions use annual fiscal
    observations.  Monthly repetition of a TTM filing must never count as
    additional observations.  The result is joined to signal months using the
    annual filing's actual public availability date.
    """
    carried_columns = [
        "annual_ni_ar1",
        "annual_ni_ivol",
        "annual_earnings_variability",
    ]
    if set(carried_columns).issubset(frame.columns):
        return frame[carried_columns].rename(
            columns={
                column: column.removeprefix("annual_") for column in carried_columns
            }
        )

    annual_columns = [
        "ts_code",
        "end_date",
        "availability_date",
        "ttm_nix",
        "ttm_ni",
        "ttm_operating_cash_flow",
        "total_assets",
    ]
    annual = frame.loc[
        pd.to_datetime(frame["end_date"]).dt.month.eq(12), annual_columns
    ].drop_duplicates(["ts_code", "end_date"], keep="last")
    annual = annual.sort_values(["ts_code", "end_date"], kind="stable").copy()
    annual["income"] = annual["ttm_nix"].fillna(annual["ttm_ni"])
    annual["assets_l1"] = _fiscal_period_lag(annual, annual["total_assets"], 12)
    annual["roa"] = positive_divide(annual["income"], annual["assets_l1"])
    annual["cash_roa"] = positive_divide(
        annual["ttm_operating_cash_flow"], annual["assets_l1"]
    )
    annual["ni_ar1"] = np.nan
    annual["ni_ivol"] = np.nan
    annual["earnings_variability"] = np.nan

    for _, stock in annual.groupby("ts_code", sort=False, observed=True):
        indexes = stock.index.to_numpy()
        roa = stock["roa"].to_numpy(dtype=float)
        cash_roa = stock["cash_roa"].to_numpy(dtype=float)
        years = pd.to_datetime(stock["end_date"]).dt.year.to_numpy(dtype=int)
        for position in range(len(stock)):
            # Five complete annual profitability observations for variability.
            if position >= 4 and np.all(
                np.diff(years[position - 4 : position + 1]) == 1
            ):
                income_sample = roa[position - 4 : position + 1]
                cash_sample = cash_roa[position - 4 : position + 1]
                if np.isfinite(income_sample).all() and np.isfinite(cash_sample).all():
                    cash_scale = cash_sample.std(ddof=1)
                    if cash_scale > 0:
                        annual.loc[indexes[position], "earnings_variability"] = (
                            income_sample.std(ddof=1) / cash_scale
                        )

            # Five annual AR(1) pairs require six consecutive annual ROA levels.
            if position < 5 or not np.all(
                np.diff(years[position - 5 : position + 1]) == 1
            ):
                continue
            sample = roa[position - 5 : position + 1]
            x = sample[:-1]
            y = sample[1:]
            if not (np.isfinite(x).all() and np.isfinite(y).all()):
                continue
            design = np.column_stack([np.ones(5), x])
            beta, *_ = np.linalg.lstsq(design, y, rcond=None)
            residual = y - design @ beta
            edf = len(y) - design.shape[1]
            if edf <= 0:
                continue
            annual.loc[indexes[position], "ni_ar1"] = beta[1]
            annual.loc[indexes[position], "ni_ivol"] = np.sqrt(
                np.sum(residual**2) / (edf + 1)
            )

    metrics = annual[
        [
            "ts_code",
            "availability_date",
            "ni_ar1",
            "ni_ivol",
            "earnings_variability",
        ]
    ].sort_values(["availability_date", "ts_code"], kind="stable")
    signals = frame[["ts_code", "month_end"]].copy()
    signals["_row"] = np.arange(len(signals))
    result = asof_reports_to_monthly(signals, metrics)
    return (
        result.sort_values("_row")
        .set_index("_row")[
            [
                "ni_ar1",
                "ni_ivol",
                "earnings_variability",
            ]
        ]
        .set_axis(frame.index)
    )


def _piotroski_f_score(
    *,
    roa: pd.Series,
    cfoa: pd.Series,
    prior_roa: pd.Series,
    leverage: pd.Series,
    prior_leverage: pd.Series,
    current_ratio: pd.Series,
    prior_current_ratio: pd.Series,
    equity_issuance: pd.Series,
    gross_margin: pd.Series,
    prior_gross_margin: pd.Series,
    asset_turnover: pd.Series,
    prior_asset_turnover: pd.Series,
) -> pd.Series:
    """Exact nine-component Piotroski score with fail-closed missingness."""
    required = pd.concat(
        [
            roa,
            cfoa,
            prior_roa,
            leverage,
            prior_leverage,
            current_ratio,
            prior_current_ratio,
            gross_margin,
            prior_gross_margin,
            asset_turnover,
            prior_asset_turnover,
        ],
        axis=1,
    )
    components = pd.concat(
        [
            roa.gt(0),
            cfoa.gt(0),
            roa.gt(prior_roa),
            cfoa.sub(roa).gt(0),
            leverage.lt(prior_leverage),
            current_ratio.gt(prior_current_ratio),
            equity_issuance.fillna(0).eq(0),
            gross_margin.gt(prior_gross_margin),
            asset_turnover.gt(prior_asset_turnover),
        ],
        axis=1,
    )
    return components.astype(float).sum(axis=1).where(required.notna().all(axis=1))


def _kaplan_zingales_index(
    *,
    income_plus_depreciation: pd.Series,
    ppe_l12: pd.Series,
    total_assets: pd.Series,
    fiscal_market_equity: pd.Series,
    book_equity: pd.Series,
    debt: pd.Series,
    shareholders_equity: pd.Series,
    fiscal_dividends: pd.Series,
    cash: pd.Series,
) -> pd.Series:
    """Exact frozen KZ coefficients, including fiscal dividends and fiscal ME."""
    leverage = safe_divide(debt, debt + shareholders_equity)
    return (
        -1.002 * positive_divide(income_plus_depreciation, ppe_l12)
        + 0.283
        * positive_divide(
            total_assets + fiscal_market_equity - book_equity, total_assets
        )
        + 3.139 * leverage
        - 39.368 * positive_divide(fiscal_dividends, ppe_l12)
        - 1.315 * positive_divide(cash, ppe_l12)
    )


def compute_accounting_factors(frame: pd.DataFrame) -> pd.DataFrame:
    """Compute accounting and accounting-market factors in the JKP133 manifest."""
    frame = add_accounting_helpers(frame)
    factor = pd.DataFrame(index=frame.index)
    factor["aliq_at"] = positive_divide(frame["aliq"], frame["at_l12"])
    factor["aliq_mat"] = positive_divide(frame["aliq"], frame["mat_l12"])
    factor["at_be"] = safe_divide(frame["at"], frame["be_positive"])
    factor["at_gr1"] = positive_divide(frame["at"], frame["at_l12"]) - 1
    factor["at_me"] = safe_divide(frame["at"], frame["me"])
    factor["at_turnover"] = safe_divide(
        frame["sales"], (frame["at"] + frame["at_l12"]) / 2
    )
    factor["be_gr1a"] = safe_divide(frame["be"] - frame["be_l12"], frame["at"])
    factor["be_me"] = safe_divide(frame["be_positive"], frame["me"])
    factor["bev_mev"] = positive_divide(frame["bev"], frame["mev"]).where(
        frame["bev"].gt(0)
    )
    capex_sale = positive_divide(frame["capex"], frame["sales"])
    capex_sale_history = pd.concat(
        [
            positive_divide(frame[f"capex_l{lag}"], frame[f"sales_l{lag}"])
            for lag in (12, 24, 36)
        ],
        axis=1,
    ).mean(axis=1, skipna=False)
    factor["capex_abn"] = positive_divide(capex_sale, capex_sale_history) - 1
    for years, lag in ((1, 12), (2, 24), (3, 36)):
        factor[f"capx_gr{years}"] = (
            positive_divide(frame["capex"], frame[f"capex_l{lag}"]) - 1
        )
    factor["cash_at"] = safe_divide(frame["cash"], frame["at"])
    factor["coa_gr1a"] = safe_divide(frame["coa"] - frame["coa_l12"], frame["at"])
    factor["col_gr1a"] = safe_divide(frame["col"] - frame["col_l12"], frame["at"])
    factor["cop_at"] = safe_divide(frame["cop"], frame["at"])
    factor["cop_atl1"] = safe_divide(frame["cop"], frame["at_l12"])
    factor["cowc_gr1a"] = safe_divide(frame["cowc"] - frame["cowc_l12"], frame["at"])
    debt_cash_flows = pd.concat(
        [
            frame["ttm_debt_borrowing"],
            frame["ttm_bond_issuance"],
            -frame["ttm_debt_repayment"],
        ],
        axis=1,
    )
    net_debt_issuance = debt_cash_flows.sum(axis=1, min_count=1).fillna(
        frame["debt"] - frame["debt_l12"]
    )
    factor["dbnetis_at"] = safe_divide(net_debt_issuance, frame["at"])
    factor["debt_gr3"] = positive_divide(frame["debt"], frame["debt_l36"]) - 1
    factor["debt_me"] = safe_divide(frame["debt"], frame["me"])
    gp_growth = (
        positive_divide(frame["gp"], (frame["gp_l12"] + frame["gp_l24"]) / 2) - 1
    )
    sale_growth = (
        positive_divide(frame["sales"], (frame["sales_l12"] + frame["sales_l24"]) / 2)
        - 1
    )
    factor["dgp_dsale"] = gp_growth - sale_growth
    for code, source in (
        ("dsale_dinv", "inventory"),
        ("dsale_drec", "receivables"),
        ("dsale_dsga", "sga"),
    ):
        comparison = (
            positive_divide(
                frame[source], (frame[f"{source}_l12"] + frame[f"{source}_l24"]) / 2
            )
            - 1
        )
        factor[code] = sale_growth - comparison
    annual_characteristics = _annual_characteristics_to_monthly(frame)
    factor["earnings_variability"] = annual_characteristics["earnings_variability"]
    factor["ebit_bev"] = positive_divide(frame["ebit"], frame["bev"])
    factor["ebit_sale"] = safe_divide(frame["ebit"], frame["sales"])
    factor["ebitda_mev"] = positive_divide(frame["ebitda"], frame["mev"])
    repurchase_ttm = (
        frame["repurchase_ttm"]
        if "repurchase_ttm" in frame
        else pd.Series(0.0, index=frame.index)
    )
    net_equity_issuance = frame["ttm_equity_issuance"] - repurchase_ttm
    factor["eqnetis_at"] = safe_divide(net_equity_issuance, frame["at"])
    roa = positive_divide(frame["nix"], frame["at_l12"])
    prior_roa = positive_divide(frame["nix_l12"], frame["at_l24"])
    cfoa = positive_divide(frame["ocf"], frame["at_l12"])
    long_term_debt = _sum_columns(frame, ("long_term_borrowing", "bonds_payable"))
    long_term_debt_l1 = _fiscal_period_lag(frame, long_term_debt, 12)
    leverage = positive_divide(long_term_debt, frame["at"])
    prior_leverage = positive_divide(long_term_debt_l1, frame["at_l12"])
    current_ratio = positive_divide(frame["ca"], frame["cl"])
    prior_current_ratio = positive_divide(frame["ca_l12"], frame["cl_l12"])
    gross_margin = positive_divide(frame["gp"], frame["sales"])
    prior_gross_margin = positive_divide(frame["gp_l12"], frame["sales_l12"])
    asset_turnover = positive_divide(frame["sales"], frame["at_l12"])
    prior_asset_turnover = positive_divide(frame["sales_l12"], frame["at_l24"])
    factor["f_score"] = _piotroski_f_score(
        roa=roa,
        cfoa=cfoa,
        prior_roa=prior_roa,
        leverage=leverage,
        prior_leverage=prior_leverage,
        current_ratio=current_ratio,
        prior_current_ratio=prior_current_ratio,
        equity_issuance=frame["ttm_equity_issuance"],
        gross_margin=gross_margin,
        prior_gross_margin=prior_gross_margin,
        asset_turnover=asset_turnover,
        prior_asset_turnover=prior_asset_turnover,
    )
    factor["fcf_me"] = safe_divide(frame["fcf"], frame["me"])
    factor["fnl_gr1a"] = safe_divide(frame["fnl"] - frame["fnl_l12"], frame["at"])
    factor["gp_at"] = safe_divide(frame["gp"], frame["at"])
    factor["gp_atl1"] = safe_divide(frame["gp"], frame["at_l12"])
    factor["inv_gr1"] = positive_divide(frame["inventory"], frame["inventory_l12"]) - 1
    factor["inv_gr1a"] = safe_divide(
        frame["inventory"] - frame["inventory_l12"], frame["at"]
    )
    ppe_l12 = _fiscal_period_lag(frame, frame["ppe_net"], 12)
    numerator = frame["nix"] + frame["depreciation"]
    fiscal_me = frame.get(
        "fiscal_market_equity_cny",
        pd.Series(np.nan, index=frame.index, dtype=float),
    )
    fiscal_dividends = frame.get(
        "fiscal_dividends_ttm_cny",
        pd.Series(np.nan, index=frame.index, dtype=float),
    )
    factor["kz_index"] = _kaplan_zingales_index(
        income_plus_depreciation=numerator,
        ppe_l12=ppe_l12,
        total_assets=frame["at"],
        fiscal_market_equity=fiscal_me,
        book_equity=frame["be"],
        debt=frame["debt"],
        shareholders_equity=frame["shareholders_equity"],
        fiscal_dividends=fiscal_dividends,
        cash=frame["cash"],
    )
    factor["lnoa_gr1a"] = safe_divide(
        frame["lnoa"] - frame["lnoa_l12"], frame["at"] + frame["at_l12"]
    )
    factor["lti_gr1a"] = safe_divide(frame["lti"] - frame["lti_l12"], frame["at"])
    factor["ncoa_gr1a"] = safe_divide(frame["ncoa"] - frame["ncoa_l12"], frame["at"])
    factor["ncol_gr1a"] = safe_divide(frame["ncol"] - frame["ncol_l12"], frame["at"])
    factor["netdebt_me"] = safe_divide(frame["net_debt"], frame["me"])
    factor["netis_at"] = safe_divide(
        frame["ttm_equity_issuance"].fillna(0) + net_debt_issuance,
        frame["at"],
    )
    factor["nfna_gr1a"] = safe_divide(frame["nfna"] - frame["nfna_l12"], frame["at"])
    factor["ni_be"] = positive_divide(frame["nix"], frame["be_positive"])
    factor["ni_ar1"] = annual_characteristics["ni_ar1"]
    factor["ni_ivol"] = annual_characteristics["ni_ivol"]
    factor["ni_inc8q"] = frame["ni_inc8q"]
    factor["ni_me"] = safe_divide(frame["nix"], frame["me"])
    # Internal helpers consumed by the frozen intrinsic-value composite.
    factor["nix_me"] = factor["ni_me"]
    factor["roe_ival"] = safe_divide(frame["nix"], (frame["be"] + frame["be_l12"]) / 2)
    at_l3 = _fiscal_period_lag(frame, frame["at"], 3)
    at_l15 = _fiscal_period_lag(frame, frame["at"], 15)
    be_l3 = _fiscal_period_lag(frame, frame["be_positive"], 3)
    be_l15 = _fiscal_period_lag(frame, frame["be_positive"], 15)
    q_ni_l12 = _fiscal_period_lag(frame, frame["q_ni"], 12)
    factor["niq_at"] = positive_divide(frame["q_ni"], at_l3)
    prior_niq_at = positive_divide(q_ni_l12, at_l15)
    factor["niq_at_chg1"] = factor["niq_at"] - prior_niq_at
    factor["niq_be"] = positive_divide(frame["q_ni"], be_l3)
    prior_niq_be = positive_divide(q_ni_l12, be_l15)
    factor["niq_be_chg1"] = factor["niq_be"] - prior_niq_be
    factor["niq_su"] = frame["niq_su"]
    factor["nncoa_gr1a"] = safe_divide(frame["nncoa"] - frame["nncoa_l12"], frame["at"])
    factor["noa_at"] = safe_divide(frame["noa"], frame["at_l12"])
    factor["noa_gr1a"] = safe_divide(frame["noa"] - frame["noa_l12"], frame["at"])
    log_assets = np.log(frame["at"].where(frame["at"].gt(0)))
    working_capital = safe_divide(frame["ca"] - frame["cl"], frame["at"])
    ohlson_change = safe_divide(
        frame["nix"] - frame["nix_l12"], frame["nix"].abs() + frame["nix_l12"].abs()
    )
    factor["o_score"] = (
        -1.32
        - 0.407 * log_assets
        + 6.03 * safe_divide(frame["debt"], frame["at"])
        - 1.43 * working_capital
        + 0.076 * safe_divide(frame["cl"], frame["ca"])
        - 1.72 * frame["lt"].gt(frame["at"]).astype(float)
        - 2.37 * safe_divide(frame["nix"], frame["at"])
        - 1.83
        * safe_divide(frame["ttm_pretax_income"] + frame["depreciation"], frame["lt"])
        + 0.285 * (frame["nix"].lt(0) & frame["nix_l12"].lt(0)).astype(float)
        - 0.52 * ohlson_change
    )
    factor["oaccruals_at"] = safe_divide(frame["oacc"], frame["at"])
    factor["oaccruals_ni"] = safe_divide(frame["oacc"], frame["nix"].abs())
    factor["ocf_at"] = safe_divide(frame["ocf"], frame["at"])
    factor["ocf_at_chg1"] = factor["ocf_at"] - safe_divide(
        frame["ocf_l12"], frame["at_l12"]
    )
    factor["ocf_me"] = safe_divide(frame["ocf"], frame["me"])
    factor["ocfq_saleq_std"] = frame["ocfq_saleq_std"]
    factor["op_at"] = safe_divide(frame["op"], frame["at"])
    factor["op_atl1"] = safe_divide(frame["op"], frame["at_l12"])
    factor["ope_be"] = safe_divide(frame["ope"], frame["be_positive"])
    factor["ope_bel1"] = safe_divide(
        frame["ope"], frame["be_l12"].where(frame["be_l12"].gt(0))
    )
    factor["opex_at"] = safe_divide(frame["cogs"] + frame["sga"], frame["at"])
    factor["pi_nix"] = positive_divide(frame["ttm_pretax_income"], frame["nix"]).where(
        frame["ttm_pretax_income"].gt(0)
    )
    factor["rd_me"] = safe_divide(frame["rd"], frame["me"])
    factor["rd_sale"] = safe_divide(frame["rd"], frame["sales"])
    factor["rd5_at"] = safe_divide(
        frame["rd"]
        + 0.8 * frame["rd_l12"]
        + 0.6 * frame["rd_l24"]
        + 0.4 * frame["rd_l36"]
        + 0.2 * frame["rd_l48"],
        frame["at"],
    )
    factor["sale_bev"] = positive_divide(frame["sales"], frame["bev"])
    factor["sale_gr1"] = positive_divide(frame["sales"], frame["sales_l12"]) - 1
    factor["sale_gr3"] = positive_divide(frame["sales"], frame["sales_l36"]) - 1
    factor["sale_me"] = safe_divide(frame["sales"], frame["me"])
    factor["saleq_gr1"] = (
        positive_divide(
            frame["q_sales"], _fiscal_period_lag(frame, frame["q_sales"], 12)
        )
        - 1
    )
    factor["saleq_su"] = frame["salesq_su"]
    factor["sti_gr1a"] = safe_divide(frame["sti"] - frame["sti_l12"], frame["at"])
    factor["taccruals_at"] = safe_divide(frame["tacc"], frame["at"])
    factor["taccruals_ni"] = safe_divide(frame["tacc"], frame["nix"].abs())
    factor["tax_gr1a"] = safe_divide(
        frame["ttm_income_tax"] - frame["income_tax_l12"], frame["at"]
    )
    factor["z_score"] = (
        1.2 * working_capital
        + 1.4 * safe_divide(frame["retained_earnings"], frame["at"])
        + 3.3 * safe_divide(frame["ebitda"], frame["at"])
        + 0.6 * safe_divide(fiscal_me, frame["lt"])
        + safe_divide(frame["sales"], frame["at"])
    )
    return factor
