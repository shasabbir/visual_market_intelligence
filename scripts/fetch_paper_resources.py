"""Download the unmodified official IEEE class/assets and registry metadata.

This helper verifies identities only. Source passage review remains a human/agent task.
"""
from pathlib import Path
import io
import json
import zipfile
import requests

ROOT=Path(__file__).resolve().parents[1]
TEMPLATE_URL="https://ieeeaccess.ieee.org/wp-content/uploads/2026/05/ACCESS_latex_template_20260513-1-1.zip"
DOIS={
    "friday2025":"10.1109/ACCESS.2025.3589063",
    "finmnas2025":"10.1016/j.asoc.2025.113581",
    "byun2026":"10.1016/j.frl.2026.109585",
    "jiang2023":"10.1111/jofi.13268",
    "lim2021":"10.1016/j.ijforecast.2021.03.012",
    "gu2020":"10.1093/rfs/hhaa009",
    "jin2021":"10.1371/journal.pone.0253121",
}

def main():
    paper=ROOT/"paper"; paper.mkdir(exist_ok=True)
    response=requests.get(TEMPLATE_URL,timeout=60); response.raise_for_status()
    archive=zipfile.ZipFile(io.BytesIO(response.content))
    copied=[]
    for member in archive.infolist():
        path=Path(member.filename)
        if member.is_dir() or "__MACOSX" in path.parts: continue
        if path.suffix.lower() in [".cls",".bst",".sty",".png",".eps",".jpg",".pfb",".tfm",".map",".fd"]:
            target=paper/path.name
            if target.exists():
                if target.read_bytes()!=archive.read(member): raise ValueError(f"Refusing to replace changed template asset {target.name}")
            else: target.write_bytes(archive.read(member))
            copied.append(path.name)
    (paper/"template-provenance.json").write_text(json.dumps(dict(url=TEMPLATE_URL,files=copied,
        retrieved_at="2026-10-11",source="official IEEE Access submission guidelines"),indent=2),encoding="utf-8")
    records=ROOT/"research"/"doi_records"; records.mkdir(parents=True,exist_ok=True)
    for key,doi in DOIS.items():
        response=requests.get(f"https://api.crossref.org/works/{doi}",timeout=60)
        response.raise_for_status(); record=response.json()["message"]
        if record["DOI"].lower()!=doi.lower(): raise ValueError("DOI mismatch")
        (records/f"{key}.json").write_text(json.dumps(record,indent=2),encoding="utf-8")
        print(key,json.dumps(dict(title=record["title"],published=record.get("published"),author=record.get("author")),ensure_ascii=True))
    print("Template assets:",copied)

if __name__=="__main__": main()
