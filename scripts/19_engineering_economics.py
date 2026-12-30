import marimo

__generated_with = "0.19.4"
app = marimo.App()


@app.cell
def _():
    import os
    import sys

    import marimo as mo
    import numpy as np
    import matplotlib.pyplot as plt

    # Shared Chapter 19 figure code (scripts/ch19_figures.py), the same source
    # used by scripts/generate_ch19_figures.py and scripts/generate_images.py.
    # The notebook may be run as "python scripts/19_engineering_economics.py",
    # through "marimo export html", or from another working directory, so put
    # this file's own directory on sys.path rather than relying on the cwd.
    try:
        _nb_dir = str(mo.notebook_dir() or "")
    except Exception:
        _nb_dir = ""
    if not _nb_dir:
        _nb_dir = os.path.dirname(os.path.abspath(__file__))
    if _nb_dir not in sys.path:
        sys.path.insert(0, _nb_dir)
    import ch19_figures as ch19
    return ch19, mo, np, plt


@app.cell
def _(mo):
    mo.md(
        """
        # Chapter 19: Engineering Economics — Example Visualizations

        Interactive graphs for selected example problems from Chapter 19,
        covering compound interest, depreciation methods, and sensitivity analysis,
        plus the figures added for cash flow diagrams, gradient series, rate of
        return, benefit-cost, after-tax analysis, replacement, inflation, capital
        budgeting, breakeven, scenarios, and life cycle cost.
        """
    )
    return


# --- 19.1.2 Compound Interest Growth ---

@app.cell
def _(mo):
    mo.md(
        """
        ## 19.1.2 Simple vs Compound vs Continuous Interest

        Starting with P = $100,000 at r = 5% nominal annual rate, the three
        interest methods diverge significantly over 20 years. Simple interest
        grows linearly, compound interest grows exponentially, and continuous
        compounding provides the upper bound.
        """
    )
    return


@app.cell
def _(np, plt):
    P = 100_000  # initial principal
    r = 0.05     # nominal annual rate
    years = np.arange(0, 21)

    # Simple interest: F = P(1 + r*n)
    f_simple = P * (1 + r * years)

    # Compound interest (annual): F = P(1 + r)^n
    f_compound = P * (1 + r) ** years

    # Continuous compounding: F = P * e^(rn)
    f_continuous = P * np.exp(r * years)

    fig1, ax1 = plt.subplots(figsize=(10, 5))
    ax1.plot(years, f_simple / 1000, "r--", linewidth=2, label="Simple Interest")
    ax1.plot(years, f_compound / 1000, "b-", linewidth=2, label="Compound Interest (annual)")
    ax1.plot(years, f_continuous / 1000, "g:", linewidth=2, label="Continuous Compounding")

    # Annotate gap at year 20
    gap = f_compound[-1] - f_simple[-1]
    ax1.annotate(f"Gap: ${gap/1000:.1f}k",
                 xy=(20, f_compound[-1] / 1000), xytext=(16, f_compound[-1] / 1000 + 8),
                 fontsize=10, color="blue",
                 arrowprops=dict(arrowstyle="->", color="blue"))

    ax1.plot(20, f_simple[-1] / 1000, "rs", markersize=8, zorder=5)
    ax1.plot(20, f_compound[-1] / 1000, "bo", markersize=8, zorder=5)
    ax1.plot(20, f_continuous[-1] / 1000, "g^", markersize=8, zorder=5)

    # Add final values
    ax1.text(20.3, f_simple[-1] / 1000, f"${f_simple[-1]/1000:.0f}k", fontsize=9, color="red", va="center")
    ax1.text(20.3, f_compound[-1] / 1000, f"${f_compound[-1]/1000:.0f}k", fontsize=9, color="blue", va="center")
    ax1.text(20.3, f_continuous[-1] / 1000 + 2, f"${f_continuous[-1]/1000:.0f}k", fontsize=9, color="green", va="center")

    ax1.set_xlabel("Years")
    ax1.set_ylabel("Future Value ($k)")
    ax1.set_title(f"Growth of $100,000 at 5% Annual Rate: Simple vs Compound vs Continuous")
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(0, 22)
    fig1.tight_layout()
    fig1
    return


# --- 19.8 Depreciation Methods Comparison ---

@app.cell
def _(mo):
    mo.md(
        """
        ## 19.8 Depreciation Methods — Book Value Comparison

        A $120,000 asset depreciated four ways over 10 years: Straight-Line (SL),
        200% Declining Balance (DDB), MACRS 10-year, and Units-of-Production (UOP)
        with variable annual usage. SL is linear; DDB and MACRS are front-loaded,
        reducing taxable income faster in early years.
        """
    )
    return


@app.cell
def _(np, plt):
    cost = 120_000
    salvage = 10_000
    life = 10

    years_dep = np.arange(0, life + 1)

    # Straight-Line
    d_sl = (cost - salvage) / life
    bv_sl = cost - d_sl * years_dep
    bv_sl = np.maximum(bv_sl, salvage)

    # 200% Declining Balance (DDB)
    d_rate = 2.0 / life  # 0.20
    bv_ddb = np.zeros(life + 1)
    bv_ddb[0] = cost
    for yr in range(1, life + 1):
        dep = d_rate * bv_ddb[yr - 1]
        # Switch to SL when SL gives larger deduction
        remaining_life = life - yr + 1
        sl_dep = (bv_ddb[yr - 1] - salvage) / remaining_life if remaining_life > 0 else 0
        dep = max(dep, sl_dep)
        bv_ddb[yr] = max(bv_ddb[yr - 1] - dep, salvage)

    # MACRS 10-year (IRS percentages, half-year convention, 11 years of deductions)
    macrs_pct = [10.00, 18.00, 14.40, 11.52, 9.22, 7.37, 6.55, 6.55, 6.56, 6.55, 3.28]
    bv_macrs = np.zeros(life + 1)
    bv_macrs[0] = cost
    for yr in range(1, life + 1):
        if yr - 1 < len(macrs_pct):
            dep = cost * macrs_pct[yr - 1] / 100
        else:
            dep = 0
        bv_macrs[yr] = max(bv_macrs[yr - 1] - dep, 0)

    # Units-of-Production (variable usage)
    total_units = 100_000
    annual_units = [8000, 12000, 14000, 11000, 10000, 9000, 8000, 10000, 9000, 9000]
    d_unit = (cost - salvage) / total_units
    bv_uop = np.zeros(life + 1)
    bv_uop[0] = cost
    for yr in range(1, life + 1):
        dep = d_unit * annual_units[yr - 1]
        bv_uop[yr] = max(bv_uop[yr - 1] - dep, salvage)

    fig2, ax2 = plt.subplots(figsize=(10, 6))
    ax2.plot(years_dep, bv_sl / 1000, "b-", linewidth=2, marker="o", markersize=5, label="Straight-Line")
    ax2.plot(years_dep, bv_ddb / 1000, "r--", linewidth=2, marker="s", markersize=5, label="200% DDB")
    ax2.plot(years_dep, bv_macrs / 1000, color="orange", linestyle="-.", linewidth=2, marker="^", markersize=5, label="MACRS 10-year")
    ax2.plot(years_dep, bv_uop / 1000, "g:", linewidth=2, marker="d", markersize=5, label="Units-of-Production")

    ax2.axhline(y=salvage / 1000, color="gray", linestyle=":", alpha=0.5, label=f"Salvage = ${salvage/1000:.0f}k")

    ax2.set_xlabel("Year")
    ax2.set_ylabel("Book Value ($k)")
    ax2.set_title(f"Depreciation Methods: $120,000 Asset over {life}-Year Life")
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(0, life)
    ax2.set_ylim(0, 130)
    fig2.tight_layout()
    fig2
    return


# --- 19.13.2 NPV Sensitivity Analysis ---

@app.cell
def _(mo):
    mo.md(
        """
        ## 19.13.2 NPV Sensitivity — Solar Carport Project

        A $1,000,000 solar carport with expected $160,000/year savings over
        15 years at 8% MARR. The NPV is highly sensitive to annual savings —
        a ±20% variation swings the NPV from $96k to $643k. The breakeven
        savings is about $116,829/year.
        """
    )
    return


@app.cell
def _(np, plt):
    initial_cost = 1_000_000
    PA_factor = 8.5595  # (P/A, 8%, 15)

    savings = np.linspace(80_000, 240_000, 300)
    npv = -initial_cost + savings * PA_factor

    # Breakeven
    breakeven = initial_cost / PA_factor  # $116,829

    # Example points
    s_low, s_base, s_high = 128_000, 160_000, 192_000
    npv_low = -initial_cost + s_low * PA_factor
    npv_base = -initial_cost + s_base * PA_factor
    npv_high = -initial_cost + s_high * PA_factor

    fig3, ax3 = plt.subplots(figsize=(10, 5))
    ax3.plot(savings / 1000, npv / 1000, "b-", linewidth=2)

    # Shade viable/not viable regions
    ax3.fill_between(savings / 1000, npv / 1000, 0, where=(npv >= 0),
                     alpha=0.1, color="green", label="NPV > 0 (viable)")
    ax3.fill_between(savings / 1000, npv / 1000, 0, where=(npv < 0),
                     alpha=0.1, color="red", label="NPV < 0 (not viable)")
    ax3.axhline(y=0, color="black", linewidth=0.8)

    # Breakeven point
    ax3.plot(breakeven / 1000, 0, "ko", markersize=10, zorder=5)
    ax3.annotate(f"Breakeven: ${breakeven/1000:.1f}k/yr",
                 xy=(breakeven / 1000, 0), xytext=(breakeven / 1000 - 15, -120),
                 fontsize=10, color="black",
                 arrowprops=dict(arrowstyle="->", color="black"),
                 bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.8))

    # Mark ±20% range
    for s, n, label, color in [(s_low, npv_low, "−20%", "red"),
                                (s_base, npv_base, "Base", "blue"),
                                (s_high, npv_high, "+20%", "green")]:
        ax3.axvline(x=s / 1000, color=color, linestyle="--", alpha=0.5)
        ax3.plot(s / 1000, n / 1000, "o", color=color, markersize=8, zorder=5)
        ax3.annotate(f"{label}\nNPV = ${n/1000:.0f}k",
                     xy=(s / 1000, n / 1000), xytext=(s / 1000 + 3, n / 1000 + 30),
                     fontsize=9, color=color)

    ax3.set_xlabel("Annual Savings ($k)")
    ax3.set_ylabel("NPV ($k)")
    ax3.set_title("NPV Sensitivity: $1M Solar Carport Project (MARR = 8%, 15-year life)")
    ax3.legend(fontsize=9, loc="upper left")
    ax3.grid(True, alpha=0.3)
    fig3.tight_layout()
    fig3
    return


# --- Figures added with the Chapter 19 figure PR (drawn by scripts/ch19_figures.py) ---


# --- 19.2.1 Cash Flow Diagram Conventions ---

@app.cell
def _(mo):
    mo.md(
        """
        ## 19.2.1 Cash Flow Diagram Conventions (Figure 19.2.1)

        Example 19.2.1: a $150,000 transformer, $35,000/year savings for 6 years, and
$10,000 salvage at the end of year 6. Upward arrows are inflows; downward
arrows are outflows.
        """
    )
    return


@app.cell
def _(ch19):
    fig_19_2_1 = ch19.fig_19_2_1()
    fig_19_2_1
    return


# --- 19.3.4 Arithmetic Gradient Series ---

@app.cell
def _(mo):
    mo.md(
        """
        ## 19.3.4 Arithmetic Gradient Series (Figure 19.3.4)

        Example 19.3.4: maintenance starts at $5,000 in year 1 and increases by
$1,200/year. Each bar is split into the base amount and the gradient part.
        """
    )
    return


@app.cell
def _(ch19):
    fig_19_3_4 = ch19.fig_19_3_4()
    fig_19_3_4
    return


# --- 19.3.5 Geometric Gradient Series ---

@app.cell
def _(mo):
    mo.md(
        """
        ## 19.3.5 Geometric Gradient Series (Figure 19.3.5)

        Example 19.3.5: $200,000 in year 1 escalating at 4%/year, i = 9%, 15 years.
Panel (b) is a comparison with g = i = 9% on the same year-1 cost.
        """
    )
    return


@app.cell
def _(ch19):
    fig_19_3_5 = ch19.fig_19_3_5()
    fig_19_3_5
    return


# --- 19.4.3 LCM Timeline for Unequal Lives ---

@app.cell
def _(mo):
    mo.md(
        """
        ## 19.4.3 LCM Timeline for Unequal Lives (Figure 19.4.3)

        Example 19.4.3: a 15-year overhead line repeated once, compared with a
30-year underground cable over the 30-year LCM at i = 6%.
        """
    )
    return


@app.cell
def _(ch19):
    fig_19_4_3 = ch19.fig_19_4_3()
    fig_19_4_3
    return


# --- 19.6.2 NPV versus Discount Rate ---

@app.cell
def _(mo):
    mo.md(
        """
        ## 19.6.2 NPV versus Discount Rate (Figure 19.6.2)

        (a) Example 19.6.1: NPV crosses zero at the IRR (13.44% by interpolation);
NPV at the 12% MARR is positive. (b) Example 19.6.2: the NPV curves of
Options A and B cross at the incremental IRR, 11.82%.
        """
    )
    return


@app.cell
def _(ch19):
    fig_19_6 = ch19.fig_19_6()
    fig_19_6
    return


# --- 19.6.3 Multiple Rates of Return ---

@app.cell
def _(mo):
    mo.md(
        """
        ## 19.6.3 Multiple Rates of Return (Figure 19.6.3)

        Illustrative cash flow −$1,000, +$3,000, −$2,200 with two positive IRRs
(27.64% and 72.36%). Example 19.6.3 itself has only one positive IRR.
        """
    )
    return


@app.cell
def _(ch19):
    fig_19_6_3 = ch19.fig_19_6_3()
    fig_19_6_3
    return


# --- 19.7.2 Incremental B/C Analysis ---

@app.cell
def _(mo):
    mo.md(
        """
        ## 19.7.2 Incremental B/C Analysis (Figure 19.7.2)

        Example 19.7.2: annual-worth benefits and costs of three automation levels,
with the incremental B/C ratios 2.06, 1.68, and 1.53.
        """
    )
    return


@app.cell
def _(ch19):
    fig_19_7_2 = ch19.fig_19_7_2()
    fig_19_7_2
    return


# --- 19.9.1 After-Tax Cash Flow and the Depreciation Tax Shield ---

@app.cell
def _(mo):
    mo.md(
        """
        ## 19.9.1 After-Tax Cash Flow and the Depreciation Tax Shield (Figure 19.9.1)

        Example 19.9.1: BTCF $120,000, straight-line depreciation $71,429/year,
tax rate 25%, ATCF $107,857/year, tax shield $17,857/year.
        """
    )
    return


@app.cell
def _(ch19):
    fig_19_9_1 = ch19.fig_19_9_1()
    fig_19_9_1
    return


# --- 19.10.1 Economic Service Life ---

@app.cell
def _(mo):
    mo.md(
        """
        ## 19.10.1 Economic Service Life (Figure 19.10.1)

        Example 19.10.1: capital recovery, maintenance annual worth, and EUAC for
1 to 8 years of additional service; the ESL is 5 years (EUAC $6,558/year).
        """
    )
    return


@app.cell
def _(ch19):
    fig_19_10_1 = ch19.fig_19_10_1()
    fig_19_10_1
    return


# --- 19.10.3 Replacement over a Study Period ---

@app.cell
def _(mo):
    mo.md(
        """
        ## 19.10.3 Replacement over a Study Period (Figure 19.10.3)

        Example 19.10.3: replace now (PW $127,492) versus keep the defender to
year 4 (PW $137,426) over a 10-year study period.
        """
    )
    return


@app.cell
def _(ch19):
    fig_19_10_3 = ch19.fig_19_10_3()
    fig_19_10_3
    return


# --- 19.11.1 Inflation: Constant Dollars vs Actual Dollars ---

@app.cell
def _(mo):
    mo.md(
        """
        ## 19.11.1 Inflation: Constant Dollars vs Actual Dollars (Figure 19.11.1)

        Example 19.11.1: $50,000/year in today's dollars, 3% inflation, 10% market
MARR. Both approaches give a present worth of about $300,950.
        """
    )
    return


@app.cell
def _(ch19):
    fig_19_11_1 = ch19.fig_19_11_1()
    fig_19_11_1
    return


# --- 19.12.1 Capital Budgeting ---

@app.cell
def _(mo):
    mo.md(
        """
        ## 19.12.1 Capital Budgeting (Figure 19.12.1)

        Example 19.12.1: total NPV of every bundle of the five projects against its
investment, with the $3.0M budget. The optimum is B + C + A + D ($480,000).
        """
    )
    return


@app.cell
def _(ch19):
    fig_19_12_1 = ch19.fig_19_12_1()
    fig_19_12_1
    return


# --- 19.13.1 Breakeven Operating Hours ---

@app.cell
def _(mo):
    mo.md(
        """
        ## 19.13.1 Breakeven Operating Hours (Figure 19.13.1)

        Example 19.13.1: total annual cost of the standard and premium motors
versus operating hours, crossing at 4,416 h/yr.
        """
    )
    return


@app.cell
def _(ch19):
    fig_19_13_1 = ch19.fig_19_13_1()
    fig_19_13_1
    return


# --- 19.13.2a Spider Plot ---

@app.cell
def _(mo):
    mo.md(
        """
        ## 19.13.2a Spider Plot (Figure 19.13.2a)

        Problem 19.13.6: NPV versus ±10% and ±20% changes in annual savings,
project life, and MARR. Savings has the steepest slope.
        """
    )
    return


@app.cell
def _(ch19):
    fig_19_13_2a = ch19.fig_19_13_2a()
    fig_19_13_2a
    return


# --- 19.13.3 Scenario Analysis ---

@app.cell
def _(mo):
    mo.md(
        """
        ## 19.13.3 Scenario Analysis (Figure 19.13.3)

        Example 19.13.3: wind turbine NPV for pessimistic (−$444,020), most likely
($286,260), and optimistic ($925,255) capacity factors.
        """
    )
    return


@app.cell
def _(ch19):
    fig_19_13_3 = ch19.fig_19_13_3()
    fig_19_13_3
    return


# --- 19.14.1 Life Cycle Cost Breakdown ---

@app.cell
def _(mo):
    mo.md(
        """
        ## 19.14.1 Life Cycle Cost Breakdown (Figure 19.14.1)

        Example 19.14.1: present worth of each LCC component for UPS Systems A
($150,769) and B ($159,118).
        """
    )
    return


@app.cell
def _(ch19):
    fig_19_14_1 = ch19.fig_19_14_1()
    fig_19_14_1
    return


# --- 19.14.2 LCOE Breakdown ---

@app.cell
def _(mo):
    mo.md(
        """
        ## 19.14.2 LCOE Breakdown (Figure 19.14.2)

        Example 19.14.2 (LCOE $70.12/MWh) and Problem 19.14.4 (LCOE $49.36/MWh),
with each cost component's contribution to the LCOE.
        """
    )
    return


@app.cell
def _(ch19):
    fig_19_14_2 = ch19.fig_19_14_2()
    fig_19_14_2
    return


if __name__ == "__main__":
    app.run()
