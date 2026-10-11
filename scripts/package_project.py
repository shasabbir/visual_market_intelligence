"""Curated artifact package, excluding virtualenvs, market data and secrets."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import zipfile

ROOT=Path(__file__).resolve().parents[1]

def main():
    pdf=ROOT/"paper"/"build"/"main.pdf"
    if not pdf.exists(): raise FileNotFoundError("Compile and inspect the draft before packaging")
    shutil.copy2(pdf,ROOT/"paper"/"vmi_draft.pdf")
    archive=ROOT/"vmi_project.zip"
    folders=["vmi","tests","scripts","configs","research","paper"]
    roots=["README.md","plan.md","requirements.txt","pytest.ini",".gitignore","vmi_kaggle.ipynb"]
    with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED) as package:
        for name in roots: package.write(ROOT/name,name)
        for name in folders:
            for path in (ROOT/name).rglob("*"):
                if not path.is_file() or any(part in ["__pycache__","build"] for part in path.relative_to(ROOT).parts): continue
                if path.suffix in [".pyc",".log",".aux",".bbl",".blg",".fls",".fdb_latexmk"]:continue
                package.write(path,path.relative_to(ROOT))
    scratch=ROOT/"tmp";scratch.mkdir(exist_ok=True)
    extraction=Path(tempfile.mkdtemp(prefix="package-check-",dir=scratch))
    with zipfile.ZipFile(archive) as package:
        for member in package.namelist():
            if Path(member).is_absolute() or ".." in Path(member).parts: raise ValueError("Unsafe package path")
        package.extractall(extraction)
    result=subprocess.run(["latexmk","-pdf","-interaction=nonstopmode","-halt-on-error","-outdir=build","main.tex"],
        cwd=extraction/"paper",capture_output=True,text=True,encoding="utf-8",errors="replace",timeout=120)
    (extraction/"clean-build.log").write_text(result.stdout+result.stderr,encoding="utf-8")
    if result.returncode: raise RuntimeError(f"Clean extracted build failed; inspect {extraction}")
    print("Packaged:",archive,"; clean extracted build passed:",extraction)

if __name__=="__main__":main()
