"""Package runnable code/notebook without modifying or compiling the open paper."""
from pathlib import Path
import ast
import json
import subprocess
import sys
import tempfile
import zipfile
import nbformat
ROOT=Path(__file__).resolve().parents[1]

def main():
    archive=ROOT/"vmi_code_20261027.zip"
    with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED) as package:
        for name in ["README.md","plan.md","requirements.txt","pytest.ini","vmi_kaggle.ipynb"]:
            package.write(ROOT/name,name)
        for folder in ["vmi","tests","scripts","configs"]:
            for path in (ROOT/folder).rglob("*"):
                if path.is_file() and "__pycache__" not in path.parts and path.suffix!=".pyc":
                    package.write(path,path.relative_to(ROOT))
        for name in ["pilot_report_20261027.md","validation.md"]:
            path=ROOT/"research"/name
            if path.is_file(): package.write(path,path.relative_to(ROOT))
    print(archive)
    scratch=ROOT/"tmp";scratch.mkdir(exist_ok=True)
    extracted=Path(tempfile.mkdtemp(prefix="code-check-",dir=scratch))
    with zipfile.ZipFile(archive) as package:
        for name in package.namelist():
            if Path(name).is_absolute() or ".." in Path(name).parts: raise ValueError("Unsafe archive path")
        package.extractall(extracted)
    notebook=nbformat.read(extracted/"vmi_kaggle.ipynb",as_version=4);nbformat.validate(notebook)
    for path in (extracted/"vmi").glob("*.py"): ast.parse(path.read_text(encoding="utf-8"))
    process=subprocess.run([sys.executable,"-m","vmi","--stage","smoke"],cwd=extracted,
        capture_output=True,text=True,encoding="utf-8",errors="replace",timeout=120)
    if process.returncode: raise RuntimeError(process.stdout+process.stderr)
    result=json.loads(process.stdout)
    if result.get("status")!="passed" or not result.get("synthetic"): raise RuntimeError("Extracted smoke did not pass")
    print("Clean extracted code package smoke passed:",extracted)

if __name__=="__main__":main()
