"""Input files, indicator definitions and shared analysis settings."""

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
OUTPUT_DIR = ROOT / "outputs"


@dataclass(frozen=True)
class Indicator:
    slug: str
    label: str
    code: str
    unit: str

    @property
    def raw_file(self):
        return f"{self.slug}.csv"

    @property
    def cleaned_file(self):
        return f"{self.slug}_cleaned.csv"


RENEWABLE_ELECTRICITY = Indicator(
    "renewable_production",
    "Renewable Electricity",
    "EG.ELC.RNWX.ZS",
    "% of electricity",
)
INDICATORS = (
    Indicator(
        "nuclear_production",
        "Nuclear Electricity",
        "EG.ELC.NUCL.ZS",
        "% of electricity",
    ),
    RENEWABLE_ELECTRICITY,
    Indicator(
        "renewable_consumption",
        "Renewable Energy Use",
        "EG.FEC.RNEW.ZS",
        "% of final energy",
    ),
    Indicator("gdp", "GDP", "NY.GDP.MKTP.CD", "current US$"),
    Indicator("inflation", "Inflation", "FP.CPI.TOTL.ZG", "annual %"),
    Indicator("exports", "Exports", "NE.EXP.GNFS.ZS", "% of GDP"),
)


def latest_decade(frame):
    return frame.loc[frame["Year"] >= frame["Year"].max() - 9]
