"""Select explicitly located, single-cell numeric aggregate tasks."""
import re
from openpyxl.utils.cell import range_boundaries

CELL = r"[A-Z]{1,3}[1-9]\d*"
OPERATIONS = {"SUM": "sum", "AVERAGE": "average", "MAX": "max(?:imum)?",
              "MIN": "min(?:imum)?", "MEDIAN": "median"}


def formula_candidate(record):
    code = re.sub(r"//[^;{}]*?(?=\bselectedSheet\.getRange\()", "", record["output"])
    match = re.fullmatch(
        r'\s*function main\(workbook:\s*ExcelScript.Workbook\)\s*\{\s*let selectedSheet\s*=\s*workbook\.getActiveWorksheet\(\);\s*'
        rf'selectedSheet\.getRange\("({CELL})"\)\.setFormulaLocal\("=([A-Za-z]+)\(({CELL}):({CELL})\)"\);\s*\}}\s*', code)
    if not match:
        raise ValueError("unsupported_formula_script")
    target, function, first, last = match.groups()
    function = function.upper()
    words = record["input"]
    refs = re.findall(rf"(?<!\w){CELL}(?!\w)", words)
    if (function not in OPERATIONS or sorted(refs) != sorted([target, first, last])
            or not re.search(r"\b" + OPERATIONS[function] + r"\b", words, re.I)
            or not re.search(re.escape(first) + r"\s*(?:-|:|\bto\b)\s*" + re.escape(last) + r"(?!\w)", words, re.I)):
        raise ValueError("ambiguous_formula_instruction")
    return {"range":target, "operation":"formula", "function":function, "inputs":first+":"+last,
            "value":f"={function}({first}:{last})"}


def configure_formula(book, spec):
    sheet = book[spec["sheet"]]
    left, top, right, bottom = range_boundaries(spec["inputs"])
    if not (left <= right <= 16384 and top <= bottom <= 1048576 and (right-left+1)*(bottom-top+1) <= 10000):
        raise ValueError("unsupported_range")
    numeric = []
    for row in sheet.iter_rows(min_row=top,max_row=bottom,min_col=left,max_col=right):
        for cell in row:
            if cell.coordinate == spec["range"] or cell.value is not None and type(cell.value) not in (int,float):
                raise ValueError("unsupported_formula_inputs")
            if cell.value is not None:
                numeric.append(cell.coordinate)
    if not numeric or sheet[spec["range"]].data_type == "f":
        raise ValueError("empty_inputs_or_preexisting_formula")
    spec["numeric_inputs"] = numeric
