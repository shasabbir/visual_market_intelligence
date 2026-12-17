"""Reproduce a missing-upload notebook configuration without downloading or training."""
from pathlib import Path
import argparse
import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

ROOT=Path(__file__).resolve().parents[1]

def main(case="missing-upload"):
    notebook=nbformat.read(ROOT/"vmi_kaggle.ipynb",as_version=4)
    settings=next(c for c in notebook.cells if c.cell_type=="code" and c.source.startswith('STAGE ='))
    if case=="skip-settings": settings.source='print("Regression fixture: configuration cell deliberately skipped")'
    else: settings.source=settings.source.replace('STAGE = "smoke"','STAGE = "pilot"',1)
    client=NotebookClient(notebook,timeout=180,kernel_name="python3",resources={"metadata":{"path":str(ROOT)}})
    try:
        client.execute()
    except CellExecutionError:
        failures=[(i,o) for i,c in enumerate(notebook.cells) for o in c.get("outputs",[]) if o.output_type=="error"]
        assert len(failures)==1
        index,error=failures[0]
        assert "check_inputs(cfg" in notebook.cells[index].source
        if case=="skip-settings":
            assert error.ename=="RuntimeError" and "Run cell 1" in error.evalue
            assert "Missing settings:" in error.evalue
            bootstrap=next(c for c in notebook.cells if c.cell_type=="code" and "SOURCES =" in c.source)
            assert bootstrap.execution_count is not None
        else:
            assert error.ename=="FileNotFoundError" and "DATA_PATH is empty" in error.evalue
            assert "No research run has started" in error.evalue
        execution=next(c for c in notebook.cells if c.cell_type=="code" and 'result = (run_historical_fold' in c.source)
        assert execution.execution_count is None
        print(f"PASS: {case} rejected actionably in preflight; experiment execution cell never ran.")
        print(error.evalue)
    else:
        raise AssertionError("Missing uploaded data must not start an experiment or select a fallback")

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--case",choices=["missing-upload","skip-settings"],default="missing-upload")
    main(parser.parse_args().case)
