"""Clean and explore the World Development Indicators snapshot."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pycountry
import pycountry_convert as pc
import seaborn as sns
from matplotlib.colors import SymLogNorm
from sklearn.decomposition import NMF
from sklearn.preprocessing import MinMaxScaler
from tensorly.decomposition import parafac

from indicators import INDICATORS, RAW_DIR, OUTPUT_DIR, latest_decade

CONTINENTS = {
    "AF": "Africa",
    "AN": "Antarctica",
    "AS": "Asia",
    "EU": "Europe",
    "NA": "North America",
    "OC": "Oceania",
    "SA": "South America",
}


def country_name(code):
    country = pycountry.countries.get(alpha_3=code)
    return country.name if country else None


def country_region(code):
    country = pycountry.countries.get(alpha_3=code)
    try:
        continent = pc.country_alpha2_to_continent_code(country.alpha_2)
    except KeyError:
        return "Unknown"
    return CONTINENTS[continent]


def load_indicator(file, indicator):
    frame = pd.read_csv(file, skiprows=4, encoding="utf-8-sig")
    if not frame["Indicator Code"].eq(indicator.code).all():
        raise ValueError(f"{file.name} does not contain only {indicator.code}")
    frame["Country Name Standardized"] = frame["Country Code"].map(country_name)
    frame = frame.dropna(subset=["Country Name Standardized"]).copy()
    frame["Region"] = frame["Country Code"].map(country_region)
    return frame


def long_format(frame):
    year_columns = frame.columns[frame.columns.str.fullmatch(r"[0-9]{4}")]
    result = frame.melt(
        id_vars=[
            "Country Code",
            "Country Name Standardized",
            "Region",
            "Indicator Name",
            "Indicator Code",
        ],
        value_vars=year_columns,
        var_name="Year",
        value_name="Value",
    )
    result["Year"] = result["Year"].astype(int)
    return result.dropna(subset=["Value"])


def export_indicator_csv(frame, indicator, output_dir):
    cleaned = long_format(frame).rename(
        columns={"Country Name Standardized": "Country Name"}
    )
    cleaned["Unit"] = indicator.unit
    columns = [
        "Country Code",
        "Country Name",
        "Region",
        "Indicator Code",
        "Indicator Name",
        "Unit",
        "Value",
        "Year",
    ]
    cleaned[columns].to_csv(output_dir / indicator.cleaned_file, index=False)


def outliers_last10(df, indicator_label, graph_dir):

    df_long = long_format(df)
    df_long = df_long.loc[df_long["Year"] >= df_long["Year"].max() - 9].copy()
    print(f"\nAnalyzing Outliers (Last 10 Years, By Region): {indicator_label}\n")
    df_long["Z Score"] = pd.Series(np.nan, index=df_long.index, dtype="float64")
    df_long["Outlier"] = False

    for region, region_data in df_long.groupby("Region"):
        values = region_data["Value"].to_numpy()
        mean = np.nanmean(values)
        std = np.nanstd(values)
        if std == 0:
            z = np.zeros(len(values))
        else:
            z = (values - mean) / std
        # Assign Z-scores back
        df_long.loc[region_data.index, "Z Score"] = z.astype("float64")
        # Standard IQR method for finding the thresholds, per region
        Q1 = np.nanpercentile(z, 25)
        Q3 = np.nanpercentile(z, 75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        outliers = (z < lower) | (z > upper)
        df_long.loc[region_data.index, "Outlier"] = outliers

    total_outliers = df_long["Outlier"].sum()
    percent_outliers = df_long["Outlier"].mean() * 100
    print(f"Total outliers found: {total_outliers} ({percent_outliers:.2f}%)")

    # Boxplot BEFORE removing outliers
    plt.figure(figsize=(6, 8))
    df_long["Z Score"].plot(kind="box")
    plt.title(f"{indicator_label} - Before Removing Outliers")
    plt.ylabel("Z Score")
    plt.tight_layout()
    plt.savefig(graph_dir / f"Boxplot_Before_{indicator_label.replace(' ', '_')}.png")
    plt.close()

    # Remove outliers
    removed_count = df_long["Outlier"].sum()
    df_long = df_long[~df_long["Outlier"]].copy()

    # Boxplot AFTER removing outliers, include number removed in title
    plt.figure(figsize=(6, 8))
    df_long["Z Score"].plot(kind="box", color="green")
    plt.title(
        f"{indicator_label} - After Removing Outliers\nRemoved: {removed_count} values, Percent of Total: {percent_outliers:.2f}%"
    )
    plt.ylabel("Z Score")
    plt.tight_layout()
    plt.savefig(graph_dir / f"Boxplot_After_{indicator_label.replace(' ', '_')}.png")
    plt.close()

    return df_long


def europe_decade_outliers(df, indicator_label, graph_dir):
    df_long = long_format(df)
    region_df = df_long[df_long["Region"] == "Europe"].copy()

    min_year, max_year = int(region_df["Year"].min()), int(region_df["Year"].max())
    intervals = []
    start = min_year
    while start <= max_year:
        end = min(start + 9, max_year)
        intervals.append((start, end))
        start = end + 1

    def assign_interval(year):
        for s, e in intervals:
            if s <= year <= e:
                return f"{s}-{e}"
        return None

    region_df["Interval"] = region_df["Year"].apply(assign_interval)

    # Calculating Z-scores inside each specific time bucket
    for interval, interval_df in region_df.groupby("Interval"):
        values = interval_df["Value"].to_numpy()
        mean = np.nanmean(values)
        std = np.nanstd(values)
        if std == 0:
            z = np.zeros(len(values))
        else:
            z = (values - mean) / std
        region_df.loc[interval_df.index, "Z Score"] = z

    Q1 = region_df["Z Score"].quantile(0.25)
    Q3 = region_df["Z Score"].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    region_df["Outlier"] = (region_df["Z Score"] < lower) | (
        region_df["Z Score"] > upper
    )
    europe_removed_count = region_df["Outlier"].sum()
    percent_removed = europe_removed_count / len(region_df) * 100

    print(f"Europe Decade Thresholds -> L: {lower:.3f}, U: {upper:.3f}")
    print(f"Europe Outliers Found: {europe_removed_count}")

    # Boxplot BEFORE removing outliers, with highlighted outliers
    plt.figure(figsize=(6, 8))
    ax = region_df["Z Score"].dropna().plot(kind="box")

    ax.axhline(lower, linestyle="--", linewidth=2, color="red")
    ax.axhline(upper, linestyle="--", linewidth=2, color="red")

    # Add numeric labels for thresholds
    ax.text(
        1.05,
        lower,
        f"Lower = {lower:.2f}",
        transform=ax.get_yaxis_transform(),
        color="red",
        fontsize=9,
    )
    ax.text(
        1.05,
        upper,
        f"Upper = {upper:.2f}",
        transform=ax.get_yaxis_transform(),
        color="red",
        fontsize=9,
    )

    plt.title(f"Europe Decades - Before Outlier Removal\n{indicator_label}")
    plt.ylabel("Z Score")
    plt.tight_layout()
    plt.savefig(
        graph_dir / f"Boxplot_Europe_Before_{indicator_label.replace(' ', '_')}.png"
    )
    plt.close()

    # Boxplot AFTER removing outliers, include number removed in title
    region_df = region_df[~region_df["Outlier"]].copy()

    plt.figure(figsize=(6, 8))
    region_df["Z Score"].dropna().plot(kind="box", color="green")
    plt.title(
        f"Europe Decades - After Outlier Removal\n"
        f"{indicator_label}\n"
        f"Removed: {europe_removed_count} values ({percent_removed:.2f}%)"
    )
    plt.ylabel("Z Score")
    plt.tight_layout()
    plt.savefig(
        graph_dir / f"Boxplot_Europe_After_{indicator_label.replace(' ', '_')}.png"
    )
    plt.close()

    return region_df


def prepare_master_dataset(dfs, indicators):
    master_list = []
    for df, indicator in zip(dfs, indicators, strict=True):
        df_long = long_format(df)
        df_long["Indicator Short"] = indicator.label
        df_long["Unit"] = indicator.unit
        master_list.append(df_long)

    full_df = pd.concat(master_list, ignore_index=True)

    return latest_decade(full_df)


def generate_time_series(master_df, graph_dir):
    # Creating time series plots for every region to spot trends
    print("\n=== PLOTTING TIME SERIES ===")
    regions = master_df["Region"].unique()
    indicators = master_df["Indicator Short"].unique()

    first_year, last_year = master_df["Year"].agg(["min", "max"])
    for region in regions:
        region_data = master_df[master_df["Region"] == region]
        if region_data.empty:
            continue

        fig, axes = plt.subplots(3, 2, figsize=(15, 12))
        fig.suptitle(
            f"{region} | Mean among reporting economies, {first_year}–{last_year}",
            fontsize=16,
        )
        axes = axes.flatten()

        for i, indicator in enumerate(indicators):
            ind_data = region_data[region_data["Indicator Short"] == indicator]
            if ind_data.empty:
                continue

            sns.lineplot(
                data=ind_data, x="Year", y="Value", ax=axes[i], marker="o", seed=42
            )

            axes[i].set_title(indicator)
            axes[i].set_xlabel("Year")
            axes[i].set_ylabel(ind_data["Unit"].iloc[0])
            axes[i].grid(True, alpha=0.3)

        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        plt.savefig(graph_dir / f"TimeSeries_{region}.png")
        plt.close()
        print(f"Graph saved for: {region}")


def analyze_relationships(master_df, graph_dir):
    # Generating Heatmaps for both Correlation and Covariance
    print("\n=== GENERATING HEATMAPS ===")
    regions = master_df["Region"].unique()
    first_year, last_year = master_df["Year"].agg(["min", "max"])

    for region in regions:
        region_data = master_df[master_df["Region"] == region]
        if region_data.empty:
            continue

        pivot_df = region_data.pivot_table(
            index=["Country Name Standardized", "Year"],
            columns="Indicator Short",
            values="Value",
        )

        # 1. Correlation Matrix
        plt.figure(figsize=(10, 8))
        corr_matrix = pivot_df.corr()
        ax = sns.heatmap(
            corr_matrix,
            annot=corr_matrix.round(2) + 0.0,
            fmt=".2f",
            cmap="vlag",
            vmin=-1,
            vmax=1,
            square=True,
        )
        ax.set(
            title=f"{region} | Pearson correlations across economy-years, {first_year}–{last_year}",
            xlabel="",
            ylabel="",
        )
        plt.xticks(rotation=30, ha="right")
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.savefig(graph_dir / f"Heatmap_Correlation_{region}.png")
        plt.close()

        # 2. Covariance Matrix
        cov_matrix = pivot_df.cov()
        print(f"\nCovariance for {region}:")
        print(cov_matrix)

        plt.figure(figsize=(10, 8))
        try:
            sns.heatmap(
                cov_matrix,
                annot=False,
                cmap="viridis",
                norm=SymLogNorm(
                    linthresh=1.0,
                    vmin=cov_matrix.min().min(),
                    vmax=cov_matrix.max().max(),
                ),
            )
            plt.title(f"Covariance Matrix (Log Scale) - {region}")
        except ValueError:
            # Fallback if the matrix is problematic (e.g. all zeros)
            sns.heatmap(cov_matrix, annot=False, cmap="viridis")
            plt.title(f"Covariance Matrix - {region}")

        plt.tight_layout()
        plt.savefig(graph_dir / f"Heatmap_Covariance_{region}.png")
        plt.close()


def perform_nmf(master_df):

    print("\n=== NMF ANALYSIS ===")

    # Pivot to Country x Indicator
    nmf_data = master_df.pivot_table(
        index="Country Name Standardized",
        columns="Indicator Short",
        values="Value",
        aggfunc="mean",
    ).fillna(0)

    scaler = MinMaxScaler()
    data_scaled = scaler.fit_transform(nmf_data)

    model = NMF(n_components=2, init="random", solver="mu", random_state=42)
    model.fit(data_scaled)
    H = model.components_

    indicators = nmf_data.columns
    for i, topic in enumerate(H):
        print(f"\nGroup {i + 1} Weights:")

        top_indices = topic.argsort()[::-1]
        for idx in top_indices:
            print(f"  {indicators[idx]}: {topic[idx]:.4f}")


def perform_tensor_decomp(master_df, graph_dir):

    print("\n=== TENSOR DECOMPOSITION ===")

    # 1. Pivot but keep Year in the index
    tensor_df = master_df.pivot_table(
        index=["Country Name Standardized", "Year"],
        columns="Indicator Short",
        values="Value",
    ).dropna()

    countries = tensor_df.index.get_level_values(0).unique()
    years = tensor_df.index.get_level_values(1).unique().sort_values()
    indicators = tensor_df.columns

    # 2. Building the 3D numpy array
    tensor_shape = (len(countries), len(years), len(indicators))
    tensor = np.zeros(tensor_shape)

    for c, country in enumerate(countries):
        for y, year in enumerate(years):
            try:
                val = tensor_df.loc[(country, year)].values
                tensor[c, y, :] = val
            except KeyError:
                pass

    # 3. Z-score normalization per indicator slice

    for i in range(len(indicators)):
        indicator_slice = tensor[:, :, i]
        mean = np.mean(indicator_slice)
        std = np.std(indicator_slice)
        if std > 0:
            tensor[:, :, i] = (indicator_slice - mean) / std

    # 4. Running PARAFAC decomposition
    rank = 3
    _, factors = parafac(tensor, rank=rank, random_state=42)

    # The 3rd factor corresponds to the Indicators
    indicator_factors = factors[2]

    print("\nTensor Patterns Found:")
    for i in range(rank):
        print(f"\nPattern {i + 1}:")
        weighted = zip(indicators, indicator_factors[:, i])
        sorted_w = sorted(weighted, key=lambda x: abs(x[1]), reverse=True)
        for ind, w in sorted_w:
            print(f"  {ind}: {w:.4f}")

    # Plotting the latent patterns
    plt.figure(figsize=(10, 5))
    plt.plot(indicators, indicator_factors)
    plt.legend([f"Pattern {i + 1}" for i in range(rank)])
    plt.title("Tensor Patterns: Indicator Groups (Normalized)")
    plt.xticks(rotation=45)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(graph_dir / "Tensor_Patterns.png")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    cleaned_dir = args.output_dir / "cleaned_data"
    graph_dir = args.output_dir / "graphs"
    cleaned_dir.mkdir(parents=True, exist_ok=True)
    graph_dir.mkdir(parents=True, exist_ok=True)

    frames = []
    for indicator in INDICATORS:
        print(f"Processing {indicator.label}")
        frame = load_indicator(RAW_DIR / indicator.raw_file, indicator)
        export_indicator_csv(frame, indicator, cleaned_dir)
        outliers_last10(frame, indicator.label, graph_dir)
        europe_decade_outliers(frame, indicator.label, graph_dir)
        frames.append(frame)

    master = prepare_master_dataset(frames, INDICATORS)
    generate_time_series(master, graph_dir)
    analyze_relationships(master, graph_dir)
    perform_nmf(master)
    perform_tensor_decomp(master, graph_dir)
    print(f"\nWrote cleaned CSVs and charts to {args.output_dir}")


if __name__ == "__main__":
    main()
