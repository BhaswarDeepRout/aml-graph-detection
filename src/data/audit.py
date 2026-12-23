"""Check the dataset's claims and traps, and write reports/data_audit.md.

Usage: python -m src.data.audit

Every number in the report is calculated here. Shortcuts are looked for in the
training days only, so the search does not learn from validation or test labels.
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.baselines.rules import flag_ach, flag_ach_same_currency, rule_metrics
from src.config import ROOT, load_config
from src.data.currency import fit_usd_rates, to_usd
from src.data.load import (
    add_account_keys,
    keep_main_period,
    read_transactions,
    sort_without_file_order,
)
from src.data.patterns import parse_patterns, tag_patterns
from src.data.split import PARTS, assign_split, candidate_splits


def summarise(df: pd.DataFrame, by) -> pd.DataFrame:
    """Transactions, laundering count and laundering rate per group."""
    out = df.groupby(by)["is_laundering"].agg(transactions="size", laundering="sum")
    out["rate"] = out["laundering"] / out["transactions"]
    return out


def check_accounts(raw: pd.DataFrame) -> dict:
    sides = [
        raw[["from_bank", "from_account"]].set_axis(["bank", "account"], axis=1),
        raw[["to_bank", "to_account"]].set_axis(["bank", "account"], axis=1),
    ]
    pairs = pd.concat(sides).drop_duplicates()
    banks = pairs["bank"].drop_duplicates()
    return {
        "account_ids": pairs["account"].nunique(),
        "bank_account_pairs": len(pairs),
        "ids_at_several_banks": int((pairs.groupby("account").size() > 1).sum()),
        "banks_as_text": len(banks),
        "banks_as_numbers": banks.astype("int64").nunique(),
    }


def check_late_rows(raw: pd.DataFrame, main: pd.DataFrame) -> dict:
    late = raw.drop(main.index)
    laundering = raw[raw["is_laundering"] == 1]
    laundering_accounts = set(laundering["sender"]) | set(laundering["receiver"])
    normal = late[late["is_laundering"] == 0]
    linked = normal["sender"].isin(laundering_accounts) | normal["receiver"].isin(
        laundering_accounts
    )
    late_laundering = late[late["is_laundering"] == 1]
    return {
        "rows": len(late),
        "laundering": len(late_laundering),
        "share": len(late_laundering) / len(late),
        "normal": len(normal),
        "normal_linked_to_laundering": int(linked.sum()),
        "laundering_in_a_pattern": int(late_laundering["pattern"].notna().sum()),
        "formats": sorted(late["payment_format"].unique()),
    }


def check_file_order(train_in_file_order: pd.DataFrame, top_share: float) -> dict:
    """How well does "flag the first rows of each day in the CSV" work?"""
    day = train_in_file_order["timestamp"].dt.normalize()
    position = day.groupby(day).cumcount() / day.groupby(day).transform("size")
    return rule_metrics(train_in_file_order, (position < top_share).astype("int8"))


def check_minute_order(df: pd.DataFrame) -> dict:
    """How well does "flag the first row of each minute" work?"""
    return rule_metrics(df, (df.groupby("timestamp").cumcount() == 0).astype("int8"))


def check_rates(main: pd.DataFrame, rates: pd.Series, min_usd: float) -> dict:
    """Do both sides of each currency conversion have the same dollar value?"""
    fx = main[main["payment_currency"] != main["receiving_currency"]]
    paid = to_usd(fx["amount_paid"], fx["payment_currency"], rates)
    received = to_usd(fx["amount_received"], fx["receiving_currency"], rates)
    gap = (paid / received - 1).abs()[paid >= min_usd]
    later = gap[fx.loc[gap.index, "split"] != "train"]
    return {
        "conversions": len(fx),
        "conversions_laundering": int(fx["is_laundering"].sum()),
        "checked": len(gap),
        "max_gap": gap.max(),
        "checked_after_train": len(later),
        "max_gap_after_train": later.max(),
    }


def summarise_patterns(tagged: pd.DataFrame) -> pd.DataFrame:
    listed = tagged[tagged["pattern"].notna()]
    return listed.groupby("pattern").agg(
        attempts=("attempt", "nunique"),
        transactions=("attempt", "size"),
        in_main_period=("in_main", "sum"),
    )


def draw_daily(main: pd.DataFrame, daily: pd.DataFrame, path) -> None:
    """Two charts, one above the other: daily volume and daily laundering rate."""
    blue, orange, ink, muted = "#257de0", "#f47230", "#191919", "#666666"
    reinvest = main[main["payment_format"] == "Reinvestment"]
    reinvest = reinvest.groupby(reinvest["timestamp"].dt.normalize()).size()
    reinvest = reinvest.reindex(daily.index, fill_value=0) / 1000
    other = daily["transactions"] / 1000 - reinvest
    x = range(len(daily))

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 6.4), sharex=True)
    style = {"width": 0.6, "edgecolor": "white", "linewidth": 1.5}
    top.bar(x, other, color=blue, label="Other payments", **style)
    top.bar(x, reinvest, bottom=other, color=orange, label="Reinvestment", **style)
    top.legend(frameon=False, loc="upper right", labelcolor=muted)
    top.set_title("Transactions per day (thousands)", loc="left", color=ink)
    for i, total in enumerate(daily["transactions"] / 1000):
        top.text(i, total + 15, f"{total:,.0f}", ha="center", color=muted, fontsize=9)

    bottom.bar(x, daily["rate"] * 100, color=blue, **style)
    bottom.set_title("Laundering rate per day (%)", loc="left", color=ink)
    for i, rate in enumerate(daily["rate"] * 100):
        bottom.text(
            i, rate + 0.004, f"{rate:.2f}", ha="center", color=muted, fontsize=9
        )
    bottom.set_xticks(list(x), [d.strftime("%a\n%d Sep") for d in daily.index])
    for ax in (top, bottom):
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#cccccc")
        ax.tick_params(length=0, colors=muted)
        ax.set_yticks([])
        ax.margins(y=0.15)
    fig.tight_layout(h_pad=2)
    fig.savefig(path, dpi=150, facecolor="white", metadata={"Software": None})
    plt.close(fig)


def table(rows: list[list], header: list[str]) -> str:
    lines = [header, ["---"] + ["---:"] * (len(header) - 1), *rows]
    return "\n".join("| " + " | ".join(str(c) for c in line) + " |" for line in lines)


def summary_rows(df: pd.DataFrame, label) -> list[list]:
    return [
        [label(i), f"{r.transactions:,.0f}", f"{r.laundering:,.0f}", f"{r.rate:.3%}"]
        for i, r in df.iterrows()
    ]


def metric_row(name: str, m: dict) -> list:
    return [
        name,
        f"{m['alerts']:,}",
        f"{m['alerts_per_day']:,.0f}",
        f"{m['caught']:,} of {m['laundering']:,}",
        f"{m['precision']:.2%}",
        f"{m['recall']:.1%}",
        f"{m['f1']:.4f}",
        f"{m['lift']:.1f}x",
    ]


def run(cfg: dict) -> tuple[dict, dict]:
    """Do every check. Returns plain numbers and the tables behind the report."""
    raw = add_account_keys(read_transactions(ROOT / cfg["paths"]["transactions"]))
    patterns = parse_patterns(ROOT / cfg["paths"]["patterns"])
    raw = tag_patterns(raw, patterns)
    main = keep_main_period(raw, cfg)
    main = main.assign(split=assign_split(main["timestamp"], cfg))
    raw["in_main"] = raw.index.isin(main.index)
    train = main[main["split"] == "train"]

    day = main["timestamp"].dt.normalize()
    daily = summarise(main, day)
    is_weekend = pd.Series(daily.index.day_of_week >= 5, index=daily.index)
    not_reinvest = main[main["payment_format"] != "Reinvestment"]
    daily_other = summarise(not_reinvest, not_reinvest["timestamp"].dt.normalize())
    # Averages per day, leaving out Reinvestment, which only happens on day one.
    week = daily_other.groupby(is_weekend)[["transactions", "laundering"]].mean()
    week["rate"] = week["laundering"] / week["transactions"]
    week["days"] = is_weekend.value_counts()

    targets = cfg["split"]["target_shares"]
    split = summarise(main, "split").loc[PARTS]
    split["share"] = split["transactions"] / len(main)
    in_patterns = main[main["pattern"].notna()]
    parts_per_attempt = in_patterns.groupby("attempt")["split"].nunique()

    rates = fit_usd_rates(train)
    val = main[main["split"] == "val"]
    main_laundering = main[main["is_laundering"] == 1]
    listed = raw["pattern"].notna()
    fields = [c for c in raw.columns if c not in ("pattern", "attempt", "in_main")]
    top_share = cfg["audit"]["file_order_top_share"]
    time_sorted = train.sort_values("timestamp", kind="stable")
    after_fix = sort_without_file_order(train, cfg["seed"])

    numbers = {
        "rows": len(raw),
        "laundering": int(raw["is_laundering"].sum()),
        "main_rows": len(main),
        "main_laundering": len(main_laundering),
        "duplicate_rows": int(raw.duplicated(fields).sum()),
        "accounts": check_accounts(raw),
        "late": check_late_rows(raw, main),
        "file_order": check_file_order(train, top_share),
        "minute_order_time_sorted": check_minute_order(time_sorted),
        "minute_order_after_fix": check_minute_order(after_fix),
        "rates": check_rates(main, rates, cfg["audit"]["rate_check_min_usd"]),
        "patterns": {
            "attempts": int(patterns["attempt"].nunique()),
            "listed": len(patterns),
            "matched": int(listed.sum()),
            "matched_laundering": int(raw.loc[listed, "is_laundering"].sum()),
            "share_all": listed.sum() / raw["is_laundering"].sum(),
            "listed_main": len(in_patterns),
            "share_main": len(in_patterns) / len(main_laundering),
            "attempts_in_main": len(parts_per_attempt),
            "attempts_across_parts": int((parts_per_attempt > 1).sum()),
        },
        "rules": {
            "ach_main": rule_metrics(main, flag_ach(main)),
            "ach_train": rule_metrics(train, flag_ach(train)),
            "ach_val": rule_metrics(val, flag_ach(val)),
            "ach_same_currency_train": rule_metrics(
                train, flag_ach_same_currency(train)
            ),
            "ach_same_currency_val": rule_metrics(val, flag_ach_same_currency(val)),
        },
        "usd_rates": rates.to_dict(),
    }
    tables = {
        "main": main,
        "daily": daily,
        "daily_other": daily_other,
        "late_daily": summarise(
            raw[~raw["in_main"]], raw.loc[~raw["in_main"], "timestamp"].dt.normalize()
        ),
        "week": week,
        "formats": summarise(train, "payment_format").sort_values(
            "rate", ascending=False
        ),
        "patterns": summarise_patterns(raw),
        "split": split,
        "split_other": summarise(not_reinvest, "split").loc[PARTS],
        "candidates": candidate_splits(daily["transactions"], targets),
    }
    return numbers, tables


def write_report(n: dict, t: dict, cfg: dict) -> str:
    acc, late, pat, fx, rules = (
        n[k] for k in ("accounts", "late", "patterns", "rates", "rules")
    )
    order = n["file_order"]
    time_sorted, fixed = n["minute_order_time_sorted"], n["minute_order_after_fix"]
    weekday, weekend = t["week"].loc[False], t["week"].loc[True]
    reinvest = t["main"][t["main"]["payment_format"] == "Reinvestment"]
    days = reinvest["timestamp"].dt.normalize().unique()
    summary = ["Transactions", "Laundering", "Rate"]

    def day_name(d):
        return d.strftime("%a %d Sep")

    split_rows = [
        [
            part,
            f"{r.transactions:,.0f}",
            f"{r.share:.1%}",
            f"{r.laundering:,.0f}",
            f"{r.rate:.3%}",
            f"{t['split_other'].loc[part, 'rate']:.3%}",
        ]
        for part, r in t["split"].iterrows()
    ]
    candidate_rows = [
        [
            f"{day_name(r.train_end)} / {day_name(r.val_end)}",
            f"{r.train:.1%}",
            f"{r.val:.1%}",
            f"{r.test:.1%}",
            f"{r.distance:.3f}",
        ]
        for r in t["candidates"].head(4).itertuples()
    ]
    pattern_rows = [
        [name, r.attempts, f"{r.transactions:,}", f"{r.in_main_period:,}"]
        for name, r in t["patterns"].iterrows()
    ]
    rate_rows = [[c, f"{r:.6g}"] for c, r in n["usd_rates"].items()]
    metric_header = [
        "Rule", "Alerts", "Per day", "Caught", "Precision", "Recall", "F1", "Lift",
    ]  # fmt: skip
    figure = cfg["paths"]["figure"].removeprefix("reports/")

    return f"""# Data audit

Generated by `python -m src.data.audit`. Do not edit by hand.

## Size

- {n["rows"]:,} transactions, {n["laundering"]:,} of them laundering (1 in {
        n["rows"] / n["laundering"]:.0f}).
- Main period only: {n["main_rows"]:,} transactions, {
        n["main_laundering"]:,} laundering (1 in {
        n["main_rows"] / n["main_laundering"]:,.0f}).
- {
        n["duplicate_rows"]
    } rows are exact copies of an earlier row. They are kept, as two equal payments in one minute are possible.

## Accounts

- {acc["account_ids"]:,} account IDs form {
        acc["bank_account_pairs"]:,} bank and ID pairs: {
        acc["ids_at_several_banks"]
    } IDs appear at more than one bank. An account is therefore identified by bank + ID.
- Bank IDs must be read as text. There are {acc["banks_as_text"]:,} of them, but only {
        acc["banks_as_numbers"]:,} if read as numbers, because leading zeros are lost.

## Rows after the main period

{table(summary_rows(t["late_daily"], day_name), ["Day", *summary])}

- {late["laundering"]:,} of {late["rows"]:,} rows are laundering: **{
        late["share"]:.1%}, not 100%**.
- Every one of the {late["rows"]:,} rows, laundering or not, is {
        " / ".join(late["formats"])
    }.
- {late["normal_linked_to_laundering"]:,} of the {
        late[
            "normal"
        ]:,} normal rows involve an account that also appears in laundering.
- {late["laundering_in_a_pattern"]:,} of the {
        late[
            "laundering"
        ]:,} laundering rows belong to a listed pattern. This looks like the simulator finishing its laundering schemes after normal activity stopped.
- The date alone would give the answer away, so these rows are dropped.

## Volume and laundering per day

![Transactions and laundering rate per day]({figure})

{table(summary_rows(t["daily"], day_name), ["Day", *summary])}

Average per day, leaving out Reinvestment:

{
        table(
            [
                [
                    name,
                    f"{r.days:.0f}",
                    f"{r.transactions:,.0f}",
                    f"{r.laundering:,.0f}",
                    f"{r.rate:.3%}",
                ]
                for name, r in (("Weekday", weekday), ("Weekend", weekend))
            ],
            ["", "Days", *summary],
        )
    }

- A weekend day has {
        weekend.transactions
        / weekday.transactions:.0%} of a weekday's transactions but {
        weekend.laundering / weekday.laundering:.0%} of its laundering, so the rate is {
        weekend.rate / weekday.rate:.1f} times higher.
- With only {
        weekend.days:.0f} weekend days, this describes the simulator's calendar and is not evidence about real laundering.
- All {len(reinvest):,} Reinvestment rows fall on {
        ", ".join(day_name(d) for d in days)
    }, and {
        int(reinvest["is_laundering"].sum())
    } are laundering. They explain that day's low rate.

## Shortcuts

Measured on the training days only.

{table(summary_rows(t["formats"], str), ["Payment format", *summary])}

- Of {fx["conversions"]:,} currency conversions in the main period, {
        fx["conversions_laundering"]
    } are laundering.

### Rule: flag every ACH payment

{
        table(
            [
                metric_row("ACH, all main days", rules["ach_main"]),
                metric_row("ACH, train", rules["ach_train"]),
                metric_row("ACH, validation", rules["ach_val"]),
                metric_row(
                    "ACH without conversion, train", rules["ach_same_currency_train"]
                ),
                metric_row(
                    "ACH without conversion, validation", rules["ach_same_currency_val"]
                ),
            ],
            metric_header,
        )
    }

The rule finds most laundering but is wrong more than {
        int((1 - rules["ach_main"]["precision"]) * 100)
    }% of the time. It has nothing to tune, so the figure for all main days is not a fitted result, though it does include the test days. Both rules are in `src/baselines/rules.py` for Milestone 2.

### File order gives away the label

- Flagging the first {
        cfg["audit"][
            "file_order_top_share"
        ]:.1%} of each training day's rows, as ordered in the CSV, catches {
        order["recall"]:.1%} of laundering with {order["precision"]:.1%} precision ({
        order["lift"]:.0f} times the base rate).
- Sorting by time does not remove this, because rows in the same minute keep their file order. After such a sort, flagging just the first row of each minute still catches {
        time_sorted["recall"]:.1%} with {time_sorted["precision"]:.1%} precision ({
        time_sorted["lift"]:.0f} times the base rate).
- The loader therefore puts rows from the same minute in a random order with a fixed seed. The same rule then catches {
        fixed["recall"]:.1%} with {fixed["precision"]:.2%} precision ({
        fixed["lift"]:.1f} times the base rate).

## Currencies

Units per US dollar, worked out from conversions in the training days:

{table(rate_rows, ["Currency", "Units per US dollar"])}

- Check: both sides of a conversion should have the same dollar value. Across {
        fx["checked"]:,} conversions worth at least ${
        cfg["audit"]["rate_check_min_usd"]:,}, the largest gap is {fx["max_gap"]:.4%}.
- For the {
        fx[
            "checked_after_train"
        ]:,} of those after the training days, the largest gap is {
        fx[
            "max_gap_after_train"
        ]:.4%}. Rates are effectively fixed, so training-day rates can be used throughout without future data.

## Patterns

{table(pattern_rows, ["Pattern", "Attempts", "Transactions", "In main period"])}

- All {pat["matched"]:,} of {
        pat["listed"]:,} listed transactions match one row in the main file, and {
        pat["matched_laundering"]:,} of those are labelled laundering.
- {pat["share_all"]:.1%} of all laundering has a pattern. In the main period it is {
        pat["share_main"]:.1%} ({pat["listed_main"]:,} of {n["main_laundering"]:,}).
- Pattern tags come from the labels. They are for analysis only and must never be model inputs.

## Proposed split

Whole-day splits closest to 60/20/20 by transactions:

{
        table(
            candidate_rows,
            ["Train ends / validation ends", "Train", "Validation", "Test", "Distance"],
        )
    }

Using the split in `configs/data.yaml`:

{
        table(
            split_rows,
            [
                "Part",
                "Transactions",
                "Share",
                "Laundering",
                "Rate",
                "Rate without Reinvestment",
            ],
        )
    }

- Validation has no weekend day and test has one, so a threshold chosen on validation may give a different number of alerts on the test Saturday.
- {pat["attempts_across_parts"]} of the {
        pat["attempts_in_main"]
    } laundering attempts seen in the main period have transactions in more than one part. That is realistic, as schemes do not stop at midnight, but it means the parts are not independent.
"""


def main() -> None:
    cfg = load_config()
    numbers, tables = run(cfg)
    paths = {k: ROOT / cfg["paths"][k] for k in ("report", "numbers", "figure")}
    paths["figure"].parent.mkdir(parents=True, exist_ok=True)
    draw_daily(tables["main"], tables["daily"], paths["figure"])
    paths["report"].write_text(write_report(numbers, tables, cfg), encoding="utf-8")
    paths["numbers"].write_text(json.dumps(numbers, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {cfg['paths']['report']}")


if __name__ == "__main__":
    main()
