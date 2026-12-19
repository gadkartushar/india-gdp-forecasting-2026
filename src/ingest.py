"""Step 1 - Ingest: strip the World Bank metadata header so Spark can read the CSV."""
import argparse
import csv
from pathlib import Path


def clean_wdi_csv(src: str, dst: str) -> int:
    """Copy a World Bank WDI country CSV, dropping the junk lines above the real header.

    Returns the number of data rows (indicators) written.
    """
    lines = Path(src).read_text(encoding="utf-8-sig").splitlines()
    header_idx = next((i for i, line in enumerate(lines)
                       if line.replace('"', "").startswith("Country Name")), None)
    if header_idx is None:
        raise ValueError("Could not find the 'Country Name' header row. Is this a WDI CSV?")

    reader = csv.DictReader(lines[header_idx:])
    if not reader.fieldnames or not {"Country Code", "Indicator Code"}.issubset(reader.fieldnames):
        raise ValueError("WDI CSV must contain Country Code and Indicator Code columns")
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with Path(dst).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=reader.fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in reader:
            if row.get("Country Code") == "IND":
                writer.writerow(row)
                count += 1
    if count == 0:
        raise ValueError("No India rows (Country Code IND) found in the downloaded WDI CSV")
    return count


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--src", required=True, help="Downloaded WDI CSV (data/incoming/...)")
    p.add_argument("--dst", default="data/raw/wdi_india.csv")
    a = p.parse_args()
    n = clean_wdi_csv(a.src, a.dst)
    print(f"[ingest] wrote {n} indicator rows to {a.dst}")


if __name__ == "__main__":
    main()
