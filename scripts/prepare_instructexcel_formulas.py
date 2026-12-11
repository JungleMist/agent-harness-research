"""Prepare the independent InstructExcel-derived formula dataset."""
from agent_research.benchmarks.adapters.workbook_tasks.instructexcel import main

if __name__ == "__main__":
    main(formulas=True)
