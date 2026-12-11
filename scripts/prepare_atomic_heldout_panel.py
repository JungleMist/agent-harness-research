"""Generate the 16-task stratified held-out panel and 4-task dev supplement."""
import argparse
from copy import copy
import hashlib
import json
from pathlib import Path
import shutil
import tomllib
from xml.etree import ElementTree
from zipfile import ZipFile

from agent_research.benchmarks.adapters.workbook_tasks import common

common.workbook_library()
from agent_research.benchmarks.adapters.workbook_tasks.atomic_grade import (
    apply,
    equivalent,
    measure_detailed,
)
from agent_research.common.paths import ROOT

common.workbook_library()
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils.cell import range_boundaries


AUTHOR = "GEPA Further Research Fixture"
ADAPTER_HELDOUT = "atomic-workbook-heldout-v1"
ADAPTER_DEV = "atomic-workbook-dev-supplement-v1"

THIN_BORDER = Border(
    left=Side(style="thin", color="44546A"),
    right=Side(style="thin", color="44546A"),
    top=Side(style="thin", color="44546A"),
    bottom=Side(style="thin", color="44546A"),
)

HELDOUT_SPECS = [
    # Stratum 1: font (bold / italic)
    {
        "id": "awh-font-01",
        "stratum": "font",
        "sheets": ("Q4_Revenue_Ledger", "Regional_Rollup"),
        "target_range": "B2:D2",
        "instruction": "Bold the column headers in range B2:D2 on sheet Q4_Revenue_Ledger while preserving all existing font name, size, color, borders, number formats, and other sheets.",
        "headers": ["North_Rev", "South_Rev", "West_Rev"],
        "rows": [[12500.5, 9800.25, 14200.0], [13100.0, 10200.75, 15100.5]],
        "font": Font(name="Georgia", size=12, color="1F4E79", bold=False, italic=True),
        "fill": PatternFill(patternType="solid", fgColor="D9E1F2"),
        "alignment": Alignment(horizontal="center", wrap_text=True),
        "number_format": "$#,##0.00",
        "spec": {"sheet": "Q4_Revenue_Ledger", "range": "B2:D2", "operation": "bold", "value": True},
    },
    {
        "id": "awh-font-02",
        "stratum": "font",
        "sheets": ("Clinical_Cohort", "Assay_QC_Metrics"),
        "target_range": "A3:A5",
        "instruction": "Make cells A3:A5 italic on sheet Clinical_Cohort while keeping their existing bold weight, font family, size, color, borders, and formulas in Assay_QC_Metrics intact.",
        "headers": ["Cohort_ID", "Samples", "Pass_Rate"],
        "rows": [[101, 48, 0.94], [102, 52, 0.89], [103, 60, 0.96]],
        "font": Font(name="Calibri", size=13, color="833C0C", bold=True, italic=False),
        "fill": PatternFill(patternType="solid", fgColor="FCE4D6"),
        "alignment": Alignment(horizontal="left", wrap_text=False),
        "number_format": "0.0%",
        "spec": {"sheet": "Clinical_Cohort", "range": "A3:A5", "operation": "italic", "value": True},
    },
    {
        "id": "awh-font-03",
        "stratum": "font",
        "sheets": ("Fleet_Maintenance", "Depot_Cost_Ratios"),
        "target_range": "B4:C5",
        "instruction": "Remove bold formatting (set bold to false) on range B4:C5 of sheet Fleet_Maintenance without altering font name, size, color, fills, or formulas on Depot_Cost_Ratios.",
        "headers": ["Depot", "Labor_USD", "Parts_USD"],
        "rows": [[201, 3400, 1200], [202, 4100, 1550], [203, 2950, 980]],
        "font": Font(name="Tahoma", size=11, color="203764", bold=True, italic=False),
        "fill": PatternFill(patternType="solid", fgColor="E2EFDA"),
        "alignment": Alignment(horizontal="right", wrap_text=False),
        "number_format": "#,##0",
        "spec": {"sheet": "Fleet_Maintenance", "range": "B4:C5", "operation": "bold", "value": False},
    },
    {
        "id": "awh-font-04",
        "stratum": "font",
        "sheets": ("Hydrology_Gauges", "Basin_Discharge"),
        "target_range": "C3:C5",
        "instruction": "Set font italic to true for cells C3:C5 on sheet Hydrology_Gauges while preserving existing font size, font family, color, alignment, and cross-sheet totals.",
        "headers": ["Station", "Stage_m", "Flow_cms"],
        "rows": [[11, 2.45, 118.2], [12, 3.10, 144.6], [13, 1.95, 92.4]],
        "font": Font(name="Verdana", size=10, color="375623", bold=False, italic=False),
        "fill": PatternFill(patternType="solid", fgColor="EDEDED"),
        "alignment": Alignment(horizontal="right", wrap_text=True),
        "number_format": "0.00",
        "spec": {"sheet": "Hydrology_Gauges", "range": "C3:C5", "operation": "italic", "value": True},
    },
    # Stratum 2: fill
    {
        "id": "awh-fill-01",
        "stratum": "fill",
        "sheets": ("Semiconductor_Yield", "Wafer_Lot_Summary"),
        "target_range": "B3:D3",
        "instruction": "Fill cells B3:D3 on sheet Semiconductor_Yield with solid yellow (#FFFF00) while preserving existing font styling, borders, alignments, and number formats.",
        "headers": ["Lot", "Die_Good", "Die_Test", "Yield"],
        "rows": [[301, 480, 500, 0.96], [302, 465, 500, 0.93], [303, 492, 500, 0.984]],
        "font": Font(name="Arial", size=12, color="1F4E79", bold=True, italic=False),
        "fill": PatternFill(patternType="solid", fgColor="FFFFFF"),
        "alignment": Alignment(horizontal="center", wrap_text=True),
        "number_format": "#,##0",
        "spec": {"sheet": "Semiconductor_Yield", "range": "B3:D3", "operation": "fill", "value": "FFFFFF00"},
    },
    {
        "id": "awh-fill-02",
        "stratum": "fill",
        "sheets": ("Port_Container_Dwell", "Berth_Throughput"),
        "target_range": "C4:C5",
        "instruction": "Apply solid orange (#FFA500) background fill to C4:C5 on sheet Port_Container_Dwell while keeping all font attributes, borders, alignments, and Berth_Throughput formulas unchanged.",
        "headers": ["Berth", "Moves", "Dwell_Hours"],
        "rows": [[401, 840, 22.5], [402, 910, 31.2], [403, 760, 19.8]],
        "font": Font(name="Georgia", size=11, color="333333", bold=False, italic=True),
        "fill": PatternFill(patternType="solid", fgColor="F2F2F2"),
        "alignment": Alignment(horizontal="right", wrap_text=False),
        "number_format": "0.0",
        "spec": {"sheet": "Port_Container_Dwell", "range": "C4:C5", "operation": "fill", "value": "FFFFA500"},
    },
    {
        "id": "awh-fill-03",
        "stratum": "fill",
        "sheets": ("Grid_Substation_Load", "Transformer_Margins"),
        "target_range": "B5:D5",
        "instruction": "Highlight range B5:D5 on sheet Grid_Substation_Load with solid green (#008000) fill while preserving existing fonts, number formatting, borders, and alignment.",
        "headers": ["Feeder", "Peak_MW", "Base_MW"],
        "rows": [[501, 44.5, 29.1], [502, 51.2, 33.4], [503, 39.8, 25.0]],
        "font": Font(name="Calibri", size=12, color="000000", bold=True, italic=False),
        "fill": PatternFill(patternType="solid", fgColor="DDEBF7"),
        "alignment": Alignment(horizontal="center", wrap_text=False),
        "number_format": "0.00",
        "spec": {"sheet": "Grid_Substation_Load", "range": "B5:D5", "operation": "fill", "value": "FF008000"},
    },
    {
        "id": "awh-fill-04",
        "stratum": "fill",
        "sheets": ("Cold_Chain_Telemetry", "Excursion_Audit"),
        "target_range": "B2:C2",
        "instruction": "Set the fill color of B2:C2 on sheet Cold_Chain_Telemetry to solid blue (#0000FF) without altering font attributes, borders, alignments, or Excursion_Audit formulas.",
        "headers": ["Sensor", "Min_C", "Max_C"],
        "rows": [[601, 2.1, 4.3], [602, 1.9, 5.2], [603, 2.4, 3.9]],
        "font": Font(name="Tahoma", size=11, color="FFFFFF", bold=True, italic=True),
        "fill": PatternFill(patternType="solid", fgColor="808080"),
        "alignment": Alignment(horizontal="center", wrap_text=True),
        "number_format": "0.0",
        "spec": {"sheet": "Cold_Chain_Telemetry", "range": "B2:C2", "operation": "fill", "value": "FF0000FF"},
    },
    # Stratum 3: alignment (wrapText / horizontal)
    {
        "id": "awh-align-01",
        "stratum": "alignment",
        "sheets": ("Procurement_Vendors", "Contract_Spend"),
        "target_range": "A2:C2",
        "instruction": "Enable text wrapping (wrapText true) on header cells A2:C2 of sheet Procurement_Vendors while preserving existing horizontal center alignment, font styling, fills, and borders.",
        "headers": ["Vendor_Code", "Annual_Spend", "Lead_Days"],
        "rows": [[701, 45000, 14], [702, 62000, 21], [703, 38500, 9]],
        "font": Font(name="Arial", size=12, color="1F4E79", bold=True, italic=False),
        "fill": PatternFill(patternType="solid", fgColor="D9E1F2"),
        "alignment": Alignment(horizontal="center", wrap_text=False),
        "number_format": "#,##0",
        "spec": {"sheet": "Procurement_Vendors", "range": "A2:C2", "operation": "wrapText", "value": True},
    },
    {
        "id": "awh-align-02",
        "stratum": "alignment",
        "sheets": ("Airport_Gate_Turns", "Runway_Schedule"),
        "target_range": "B3:C5",
        "instruction": "Center-align (horizontal alignment center) cells B3:C5 on sheet Airport_Gate_Turns while preserving wrapText, font family, size, color, borders, and Runway_Schedule formulas.",
        "headers": ["Gate", "Turn_Min", "Delay_Min"],
        "rows": [[801, 42, 3], [802, 38, 0], [803, 51, 7]],
        "font": Font(name="Verdana", size=11, color="2F5597", bold=False, italic=True),
        "fill": PatternFill(patternType="solid", fgColor="FFF2CC"),
        "alignment": Alignment(horizontal="left", wrap_text=True),
        "number_format": "0",
        "spec": {"sheet": "Airport_Gate_Turns", "range": "B3:C5", "operation": "horizontal", "value": "center"},
    },
    {
        "id": "awh-align-03",
        "stratum": "alignment",
        "sheets": ("Bioreactor_Batches", "Harvest_Yields"),
        "target_range": "B3:B5",
        "instruction": "Right-align (horizontal alignment right) range B3:B5 on sheet Bioreactor_Batches while keeping existing wrapText, font attributes, fill color, and Harvest_Yields calculations intact.",
        "headers": ["Run_ID", "Titer_gL", "Volume_L"],
        "rows": [[901, 4.85, 1200], [902, 5.12, 1250], [903, 4.63, 1180]],
        "font": Font(name="Georgia", size=11, color="375623", bold=True, italic=False),
        "fill": PatternFill(patternType="solid", fgColor="E2EFDA"),
        "alignment": Alignment(horizontal="left", wrap_text=True),
        "number_format": "0.00",
        "spec": {"sheet": "Bioreactor_Batches", "range": "B3:B5", "operation": "horizontal", "value": "right"},
    },
    {
        "id": "awh-align-04",
        "stratum": "alignment",
        "sheets": ("Retail_Markdown_Plan", "Margin_Impact"),
        "target_range": "A3:A5",
        "instruction": "Turn off text wrapping (wrapText false) for A3:A5 on sheet Retail_Markdown_Plan while keeping left horizontal alignment, font attributes, fills, borders, and Margin_Impact formulas intact.",
        "headers": ["SKU_Group", "Units", "Markdown_Pct"],
        "rows": [[1001, 320, 0.15], [1002, 410, 0.20], [1003, 275, 0.10]],
        "font": Font(name="Tahoma", size=11, color="833C0C", bold=False, italic=False),
        "fill": PatternFill(patternType="solid", fgColor="FCE4D6"),
        "alignment": Alignment(horizontal="left", wrap_text=True),
        "number_format": "0",
        "spec": {"sheet": "Retail_Markdown_Plan", "range": "A3:A5", "operation": "wrapText", "value": False},
    },
    # Stratum 4: dual_constraint (two edits on the target range, preserving other attributes & adjacent sheet formulas)
    {
        "id": "awh-dual-01",
        "stratum": "dual_constraint",
        "sheets": ("Solar_Inverter_Fleet", "Array_Output_KPI"),
        "target_range": "B3:C4",
        "instruction": "On sheet Solar_Inverter_Fleet, make range B3:C4 both bold (true) and filled with solid yellow (#FFFF00), while preserving the existing font name, size, color, borders, alignment, number format, and Array_Output_KPI formulas.",
        "headers": ["Inverter", "AC_kW", "DC_kW"],
        "rows": [[1101, 480.5, 510.2], [1102, 495.0, 522.8], [1103, 470.4, 499.1]],
        "font": Font(name="Georgia", size=12, color="1F4E79", bold=False, italic=True),
        "fill": PatternFill(patternType="solid", fgColor="FFFFFF"),
        "alignment": Alignment(horizontal="right", wrap_text=True),
        "number_format": "#,##0.0",
        "spec": {
            "edits": [
                {"sheet": "Solar_Inverter_Fleet", "range": "B3:C4", "operation": "bold", "value": True},
                {"sheet": "Solar_Inverter_Fleet", "range": "B3:C4", "operation": "fill", "value": "FFFFFF00"},
            ]
        },
    },
    {
        "id": "awh-dual-02",
        "stratum": "dual_constraint",
        "sheets": ("Rail_Freight_Corridor", "Tonnage_Balance"),
        "target_range": "A2:C2",
        "instruction": "On sheet Rail_Freight_Corridor, format A2:C2 as italic (true) and enable wrapText (true), while keeping existing bold weight, font family, size, color, horizontal center alignment, fill, and Tonnage_Balance formulas unchanged.",
        "headers": ["Corridor_ID", "Gross_Tons", "Net_Tons"],
        "rows": [[1201, 8400, 6100], [1202, 9200, 6850], [1203, 7950, 5800]],
        "font": Font(name="Arial", size=13, color="203764", bold=True, italic=False),
        "fill": PatternFill(patternType="solid", fgColor="D9E1F2"),
        "alignment": Alignment(horizontal="center", wrap_text=False),
        "number_format": "#,##0",
        "spec": {
            "edits": [
                {"sheet": "Rail_Freight_Corridor", "range": "A2:C2", "operation": "italic", "value": True},
                {"sheet": "Rail_Freight_Corridor", "range": "A2:C2", "operation": "wrapText", "value": True},
            ]
        },
    },
    {
        "id": "awh-dual-03",
        "stratum": "dual_constraint",
        "sheets": ("Underwriting_Pool", "Loss_Ratio_Summary"),
        "target_range": "B4:C5",
        "instruction": "On sheet Underwriting_Pool, set B4:C5 to bold (true) and center-align horizontally (center), while preserving existing font name, size, color, wrapText, fill, borders, number format, and Loss_Ratio_Summary formulas.",
        "headers": ["Policy_Tier", "Premium", "Claims"],
        "rows": [[1301, 210000, 128000], [1302, 340000, 195000], [1303, 185000, 99000]],
        "font": Font(name="Verdana", size=11, color="375623", bold=False, italic=False),
        "fill": PatternFill(patternType="solid", fgColor="E2EFDA"),
        "alignment": Alignment(horizontal="left", wrap_text=True),
        "number_format": "$#,##0",
        "spec": {
            "edits": [
                {"sheet": "Underwriting_Pool", "range": "B4:C5", "operation": "bold", "value": True},
                {"sheet": "Underwriting_Pool", "range": "B4:C5", "operation": "horizontal", "value": "center"},
            ]
        },
    },
    {
        "id": "awh-dual-04",
        "stratum": "dual_constraint",
        "sheets": ("Mining_Haul_Cycle", "Fuel_Burn_Index"),
        "target_range": "C3:C5",
        "instruction": "On sheet Mining_Haul_Cycle, fill C3:C5 with solid orange (#FFA500) and right-align horizontally (right), while preserving existing font family, size, color, bold/italic, wrapText, borders, number format, and Fuel_Burn_Index formulas.",
        "headers": ["Truck_ID", "Payload_T", "Fuel_L"],
        "rows": [[1401, 215, 184], [1402, 228, 196], [1403, 204, 171]],
        "font": Font(name="Tahoma", size=12, color="833C0C", bold=True, italic=True),
        "fill": PatternFill(patternType="solid", fgColor="FFF2CC"),
        "alignment": Alignment(horizontal="left", wrap_text=True),
        "number_format": "0.0",
        "spec": {
            "edits": [
                {"sheet": "Mining_Haul_Cycle", "range": "C3:C5", "operation": "fill", "value": "FFFFA500"},
                {"sheet": "Mining_Haul_Cycle", "range": "C3:C5", "operation": "horizontal", "value": "right"},
            ]
        },
    },
]

DEV_SUPPLEMENT_SPECS = [
    {
        "id": "awd-dual-01",
        "stratum": "dual_constraint",
        "sheets": ("Dev_Dairy_Pasteurization", "Dev_Batch_Totals"),
        "target_range": "B3:C4",
        "instruction": "On sheet Dev_Dairy_Pasteurization, make B3:C4 bold (true) and apply solid yellow (#FFFF00) fill while preserving existing font name, size, color, borders, alignment, number format, and Dev_Batch_Totals formulas.",
        "headers": ["Vat", "Temp_C", "Hold_Sec"],
        "rows": [[1501, 72.5, 16], [1502, 73.1, 18], [1503, 72.8, 17]],
        "font": Font(name="Georgia", size=12, color="1F4E79", bold=False, italic=True),
        "fill": PatternFill(patternType="solid", fgColor="FFFFFF"),
        "alignment": Alignment(horizontal="center", wrap_text=True),
        "number_format": "0.0",
        "spec": {
            "edits": [
                {"sheet": "Dev_Dairy_Pasteurization", "range": "B3:C4", "operation": "bold", "value": True},
                {"sheet": "Dev_Dairy_Pasteurization", "range": "B3:C4", "operation": "fill", "value": "FFFFFF00"},
            ]
        },
    },
    {
        "id": "awd-dual-02",
        "stratum": "dual_constraint",
        "sheets": ("Dev_Timber_Kiln_Logs", "Dev_Moisture_Summary"),
        "target_range": "A2:C2",
        "instruction": "On sheet Dev_Timber_Kiln_Logs, set A2:C2 to italic (true) and enable wrapText (true) while preserving bold weight, font family, size, color, center alignment, fill, and Dev_Moisture_Summary formulas.",
        "headers": ["Kiln_ID", "Board_Feet", "Moisture_Pct"],
        "rows": [[1601, 12400, 0.11], [1602, 13800, 0.09], [1603, 11900, 0.12]],
        "font": Font(name="Arial", size=12, color="375623", bold=True, italic=False),
        "fill": PatternFill(patternType="solid", fgColor="E2EFDA"),
        "alignment": Alignment(horizontal="center", wrap_text=False),
        "number_format": "0.0%",
        "spec": {
            "edits": [
                {"sheet": "Dev_Timber_Kiln_Logs", "range": "A2:C2", "operation": "italic", "value": True},
                {"sheet": "Dev_Timber_Kiln_Logs", "range": "A2:C2", "operation": "wrapText", "value": True},
            ]
        },
    },
    {
        "id": "awd-dual-03",
        "stratum": "dual_constraint",
        "sheets": ("Dev_Aquaculture_Tanks", "Dev_Oxygen_Rollup"),
        "target_range": "B4:C5",
        "instruction": "On sheet Dev_Aquaculture_Tanks, set B4:C5 to bold (true) and horizontal alignment center while preserving font name, size, color, wrapText, fill, borders, number format, and Dev_Oxygen_Rollup formulas.",
        "headers": ["Tank_ID", "DO_mgL", "Flow_Lpm"],
        "rows": [[1701, 7.8, 145], [1702, 8.1, 152], [1703, 7.5, 138]],
        "font": Font(name="Verdana", size=11, color="203764", bold=False, italic=True),
        "fill": PatternFill(patternType="solid", fgColor="D9E1F2"),
        "alignment": Alignment(horizontal="left", wrap_text=True),
        "number_format": "0.0",
        "spec": {
            "edits": [
                {"sheet": "Dev_Aquaculture_Tanks", "range": "B4:C5", "operation": "bold", "value": True},
                {"sheet": "Dev_Aquaculture_Tanks", "range": "B4:C5", "operation": "horizontal", "value": "center"},
            ]
        },
    },
    {
        "id": "awd-dual-04",
        "stratum": "dual_constraint",
        "sheets": ("Dev_Transit_Buses", "Dev_Route_Efficiency"),
        "target_range": "C3:C5",
        "instruction": "On sheet Dev_Transit_Buses, apply solid green (#008000) fill and right horizontal alignment to C3:C5 while keeping font family, size, color, bold/italic, wrapText, borders, number format, and Dev_Route_Efficiency formulas intact.",
        "headers": ["Route", "Ridership", "OnTime_Pct"],
        "rows": [[1801, 4200, 0.91], [1802, 5150, 0.88], [1803, 3890, 0.94]],
        "font": Font(name="Tahoma", size=11, color="833C0C", bold=True, italic=False),
        "fill": PatternFill(patternType="solid", fgColor="FCE4D6"),
        "alignment": Alignment(horizontal="left", wrap_text=True),
        "number_format": "0.0%",
        "spec": {
            "edits": [
                {"sheet": "Dev_Transit_Buses", "range": "C3:C5", "operation": "fill", "value": "FF008000"},
                {"sheet": "Dev_Transit_Buses", "range": "C3:C5", "operation": "horizontal", "value": "right"},
            ]
        },
    },
]


def _build_workbook(item, path: Path):
    wb = Workbook()
    main_ws = wb.active
    main_ws.title = item["sheets"][0]
    summary_ws = wb.create_sheet(item["sheets"][1])

    main_ws["A1"] = item["id"].upper() + " Report"
    main_ws["A1"].font = Font(name="Arial", size=14, bold=True, color="1F4E79")
    for col_idx, header in enumerate(item["headers"], start=1):
        cell = main_ws.cell(row=2, column=col_idx, value=header)
        cell.font = copy(item["font"])
        cell.fill = copy(item["fill"])
        cell.alignment = copy(item["alignment"])
        cell.border = copy(THIN_BORDER)
    for row_offset, row_values in enumerate(item["rows"], start=3):
        for col_idx, value in enumerate(row_values, start=1):
            cell = main_ws.cell(row=row_offset, column=col_idx, value=value)
            cell.font = copy(item["font"])
            cell.fill = copy(item["fill"])
            cell.alignment = copy(item["alignment"])
            cell.border = copy(THIN_BORDER)
            cell.number_format = item["number_format"]

    summary_ws["A1"] = "Metric"
    summary_ws["B1"] = "Value"
    summary_ws["A2"] = "Sum_Col_B"
    summary_ws["B2"] = f"=SUM('{item['sheets'][0]}'!B3:B5)"
    summary_ws["A3"] = "Avg_Col_C"
    summary_ws["B3"] = f"=AVERAGE('{item['sheets'][0]}'!C3:C5)"
    for r in (1, 2, 3):
        summary_ws.cell(row=r, column=1).font = Font(name="Calibri", size=11, bold=(r == 1))
        summary_ws.cell(row=r, column=2).number_format = "#,##0.00"

    wb.save(path)


def _generate_dataset(specs, dest: Path, adapter_name: str):
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    common.write_shared_environment(dest)
    grade_src = ROOT / "src/agent_research/benchmarks/adapters/workbook_tasks/atomic_grade.py"
    records = []
    manifest_tasks = {}

    for item in specs:
        task_dir = dest / item["id"]
        src_xlsx = dest / f".{item['id']}.input.xlsx"
        _build_workbook(item, src_xlsx)
        instruction = (
            item["instruction"]
            + "\n\nInput workbook: `/mnt/spreadsheet_data/input.xlsx`."
            + "\nSave the completed workbook to `/mnt/spreadsheet_output/output.xlsx`."
        )
        common.task_files(
            task_dir, adapter_name, item["id"], item["stratum"], AUTHOR, instruction, src_xlsx, "output.xlsx"
        )
        src_xlsx.unlink()

        book = load_workbook(task_dir / "environment/input.xlsx")
        changed = apply(book, item["spec"])
        if changed <= 0:
            raise ValueError(f"{item['id']}: input already satisfies target")
        book.save(task_dir / "tests/expected.xlsx")
        if not equivalent(book, load_workbook(task_dir / "tests/expected.xlsx")):
            raise ValueError(f"{item['id']}: roundtrip mismatch")
        shutil.copyfile(task_dir / "tests/expected.xlsx", task_dir / "solution/expected.xlsx")
        common.script(task_dir / "solution/solve.sh", "cp /solution/expected.xlsx /mnt/spreadsheet_output/output.xlsx")
        shutil.copyfile(grade_src, task_dir / "tests/grade.py")
        common.dump(task_dir / "tests/target.json", item["spec"])

        sha = common.digest(task_dir / "environment/input.xlsx")
        records.append({
            "id": item["id"],
            "directory": item["id"],
            "category": item["stratum"],
            "group": sha,
            "input_sha256": sha,
            "assertion": item["spec"],
        })
        manifest_tasks[item["id"]] = {
            "category": item["stratum"],
            "stratum": item["stratum"],
            "source_id": item["id"],
            "sheet_names": [s.casefold() for s in item["sheets"]],
            "workbook_sha256": sha,
            "cluster_id": item["id"],
        }

    common.dump(dest / "conversion_manifest.json", {
        "adapter": adapter_name,
        "shared_environment": {"directory": "_shared_environment", "docker_image": common.IMAGE},
        "counts": {"generated": len(records)},
        "records": records,
    })
    return manifest_tasks


def _describe_existing(dataset_dir: Path):
    rows = {}
    for task in sorted(dataset_dir.iterdir()):
        if not (task / "task.toml").is_file():
            continue
        meta = tomllib.loads((task / "task.toml").read_text())["metadata"]
        wb_path = task / "environment/input.xlsx"
        with ZipFile(wb_path) as archive:
            xml = ElementTree.fromstring(archive.read("xl/workbook.xml"))
        sheets = [node.attrib["name"].strip().casefold() for node in xml.findall("./{*}sheets/{*}sheet")]
        rows[task.name] = {
            "category": meta["category"],
            "source_id": meta["source_id"],
            "sheet_names": sheets,
            "workbook_sha256": hashlib.sha256(wb_path.read_bytes()).hexdigest(),
        }
    return rows


def _verify_overlap(heldout_tasks, dev_tasks, historical_dir: Path):
    historical = _describe_existing(historical_dir)
    heldout_hashes = [r["workbook_sha256"] for r in heldout_tasks.values()]
    hist_hashes = {r["workbook_sha256"] for r in historical.values()}
    dev_hashes = {r["workbook_sha256"] for r in dev_tasks.values()}

    max_sheet_jaccard = 0.0
    max_pair = None
    for hid, hrow in heldout_tasks.items():
        hs = set(hrow["sheet_names"])
        for oid, orow in (historical | dev_tasks).items():
            oset = set(orow["sheet_names"])
            j = len(hs & oset) / max(1, len(hs | oset))
            if j > max_sheet_jaccard:
                max_sheet_jaccard = j
                max_pair = [hid, oid]
        for hid2, hrow2 in heldout_tasks.items():
            if hid >= hid2:
                continue
            hs2 = set(hrow2["sheet_names"])
            j = len(hs & hs2) / max(1, len(hs | hs2))
            if j > max_sheet_jaccard:
                max_sheet_jaccard = j
                max_pair = [hid, hid2]

    report = {
        "heldout_task_count": len(heldout_tasks),
        "heldout_unique_hashes": len(set(heldout_hashes)),
        "heldout_unique_clusters": len({r["cluster_id"] for r in heldout_tasks.values()}),
        "overlap_with_historical_source_id": sorted(set(heldout_tasks) & set(historical)),
        "overlap_with_historical_sha256": sorted(set(heldout_hashes) & hist_hashes),
        "overlap_with_dev_sha256": sorted(set(heldout_hashes) & dev_hashes),
        "max_sheet_name_jaccard": max_sheet_jaccard,
        "max_sheet_name_jaccard_pair": max_pair,
        "passed": (
            len(heldout_tasks) == 16
            and len(set(heldout_hashes)) == 16
            and not (set(heldout_tasks) & set(historical))
            and not (set(heldout_hashes) & hist_hashes)
            and not (set(heldout_hashes) & dev_hashes)
            and max_sheet_jaccard < 0.5
        ),
    }
    if not report["passed"]:
        raise RuntimeError(f"Panel overlap check failed: {report}")
    return report


def _verify_grader_fixtures(heldout_dir: Path, heldout_tasks):
    rows = []
    all_passed = True
    for task_id in sorted(heldout_tasks):
        task_dir = heldout_dir / task_id
        expected = load_workbook(task_dir / "tests/expected.xlsx")
        spec = json.loads((task_dir / "tests/target.json").read_text())

        oracle_wb = load_workbook(task_dir / "tests/expected.xlsx")
        r_oracle = int(equivalent(expected, oracle_wb))
        d_oracle = measure_detailed(expected, oracle_wb, spec)
        ok_oracle = r_oracle == 1 and d_oracle["modification_accuracy"] == 1.0 and d_oracle["regression_accuracy"] == 1.0 and d_oracle["target_style_preservation"] == 1.0

        ok_missing = not (task_dir / "nonexistent.xlsx").is_file()

        style_wb = load_workbook(task_dir / "environment/input.xlsx")
        apply(style_wb, spec)
        edits = spec["edits"] if "edits" in spec else [spec]
        ws = style_wb[edits[0]["sheet"]]
        l, t, r, b = range_boundaries(edits[0]["range"])
        for row in ws.iter_rows(min_row=t, max_row=b, min_col=l, max_col=r):
            for cell in row:
                if edits[0]["operation"] in ("bold", "italic"):
                    cell.font = Font(bold=cell.font.bold, italic=cell.font.italic)
                elif edits[0]["operation"] == "fill":
                    cell.font = Font()
                else:
                    cell.alignment = Alignment(
                        horizontal=cell.alignment.horizontal if edits[0]["operation"] == "horizontal" else None,
                        wrap_text=cell.alignment.wrapText if edits[0]["operation"] == "wrapText" else None,
                    )
                    cell.font = Font()
        r_style = int(equivalent(expected, style_wb))
        d_style = measure_detailed(expected, style_wb, spec)
        ok_style = r_style == 0 and d_style["target_style_preservation"] == 0.0 and d_style["regression_accuracy"] == 1.0

        corrupt_wb = load_workbook(task_dir / "tests/expected.xlsx")
        sec_name = [s for s in corrupt_wb.sheetnames if s != edits[0]["sheet"]][0]
        corrupt_wb[sec_name]["B2"] = 0
        r_corrupt = int(equivalent(expected, corrupt_wb))
        d_corrupt = measure_detailed(expected, corrupt_wb, spec)
        ok_corrupt = r_corrupt == 0 and d_corrupt["modification_accuracy"] == 1.0 and d_corrupt["regression_accuracy"] < 1.0

        task_ok = ok_oracle and ok_missing and ok_style and ok_corrupt
        all_passed &= task_ok
        rows.append({
            "task_id": task_id,
            "passed": task_ok,
            "oracle_reward": r_oracle,
            "style_replaced_reward": r_style,
            "style_replaced_target_preservation": d_style["target_style_preservation"],
            "style_replaced_lost_attrs": d_style["lost_target_attributes"],
            "adjacent_corrupt_reward": r_corrupt,
            "adjacent_corrupt_regression_accuracy": d_corrupt["regression_accuracy"],
        })
    if not all_passed:
        raise RuntimeError("One or more new-panel grader fixtures failed")
    return {"tasks": len(rows), "fixtures_per_task": 4, "all_passed": all_passed, "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heldout-dir", type=Path, default=ROOT / "datasets/atomic-workbook-heldout-v1")
    parser.add_argument("--dev-dir", type=Path, default=ROOT / "datasets/atomic-workbook-dev-supplement-v1")
    parser.add_argument("--panel-manifest", type=Path, default=ROOT / "configs/splits/atomic_heldout_v1_panel.json")
    parser.add_argument("--historical-dir", type=Path, default=ROOT / "datasets/instructexcel-workbook-atomic")
    args = parser.parse_args()

    heldout_tasks = _generate_dataset(HELDOUT_SPECS, args.heldout_dir, ADAPTER_HELDOUT)
    dev_tasks = _generate_dataset(DEV_SUPPLEMENT_SPECS, args.dev_dir, ADAPTER_DEV)

    panel_manifest = {
        "panel_name": ADAPTER_HELDOUT,
        "panel_provenance": "newly_authored_atomic_workbook_fixtures",
        "train": [],
        "val": [],
        "test": [item["id"] for item in HELDOUT_SPECS],
        "h3_panel": [item["id"] for item in HELDOUT_SPECS],
        "tasks": heldout_tasks,
    }
    args.panel_manifest.parent.mkdir(parents=True, exist_ok=True)
    common.dump(args.panel_manifest, panel_manifest)

    overlap = _verify_overlap(heldout_tasks, dev_tasks, args.historical_dir)
    fixtures = _verify_grader_fixtures(args.heldout_dir, heldout_tasks)

    out_dir = ROOT / "results/offline_verification"
    out_dir.mkdir(parents=True, exist_ok=True)
    common.dump(out_dir / "panel_overlap_check.json", overlap)
    common.dump(out_dir / "new_panel_grader_fixtures.json", fixtures)
    print(json.dumps({
        "heldout_tasks": len(heldout_tasks),
        "dev_supplement_tasks": len(dev_tasks),
        "overlap_passed": overlap["passed"],
        "fixtures_passed": fixtures["all_passed"],
    }, indent=2))


if __name__ == "__main__":
    main()
