"""Unisce i risultati di più run: `python scripts/merge_eval.py base.json rerun.json [altro.json ...] -o eval/results/final.json`.
Le righe dei file successivi sostituiscono quelle con lo stesso id; il riepilogo è ricalcolato."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, "src")
from nlp_agent.evaluation import summarize, to_markdown

ap = argparse.ArgumentParser()
ap.add_argument("files", nargs="+")
ap.add_argument("-o", "--out", default="eval/results/final.json")
args = ap.parse_args()

rows: dict[str, dict] = {}
order: list[str] = []
for f in args.files:
    for r in json.loads(Path(f).read_text(encoding="utf-8"))["rows"]:
        if r["id"] not in rows:
            order.append(r["id"])
        rows[r["id"]] = r
merged = [rows[i] for i in order]
result = {"rows": merged, "summary": summarize(merged), "interrupted": None}
Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
print(to_markdown(result["summary"]))
failed = [r["id"] for r in merged if r.get("correct") is False]
src = [r["id"] for r in merged if r.get("source_file_ok") is False]
print(f"\nRighe: {len(merged)}  |  risposta sbagliata: {failed}  |  file atteso assente dalle fonti: {src}\nSalvato in {args.out}")
