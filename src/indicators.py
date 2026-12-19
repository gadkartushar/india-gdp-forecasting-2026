from pathlib import Path


USD_TRILLION_CODES = {
    "NY.GDP.MKTP.CD",
    "NV.AGR.TOTL.CD",
    "NV.IND.TOTL.CD",
    "NV.IND.MANF.CD",
    "NV.SRV.TOTL.CD",
    "BX.GSR.CCIS.CD",
}


def read_indicator_list(path: str) -> list:
    """Read WDI codes from a text file; ignore blank lines and '#' comments."""
    codes = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            codes.append(line)
    return list(dict.fromkeys(codes))  # de-duplicate, keep order
