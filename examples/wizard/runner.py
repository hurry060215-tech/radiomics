"""Run local analysis commands and retain an editable recipe and linked results."""

import html
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[2]


def portable(value, output):
    value = str(value)
    if value == sys.executable:
        return "{python}"
    path = Path(value)
    if path.is_absolute():
        for base, tag in ((output, "{output}"), (ROOT, "{repo}")):
            try:
                return tag + "/" + path.relative_to(base).as_posix()
            except ValueError:
                continue
    return value


REPLAY = '''"""Repeat this recipe in a fresh output directory: python replay.py NEW_OUTPUT."""
import json
import os
import subprocess
import sys
from pathlib import Path

recipe = json.loads(Path(__file__).with_name("workflow.json").read_text(encoding="utf-8"))
root = Path(recipe["repository"])
out = Path(sys.argv[1]).resolve()
out.mkdir(parents=True, exist_ok=False)
for step in recipe["commands"]:
    args = [arg.replace("{python}", sys.executable).replace("{repo}", str(root))
            .replace("{output}", str(out)) for arg in step]
    env = {**os.environ, "PYTHONUTF8": "1", "MPLBACKEND": "Agg"}
    subprocess.run(args, cwd=root, env=env, check=True)
'''


def result_page(output, status):
    groups = {"图表": [], "结果表": [], "模型与运行记录": []}
    for path in sorted(output.rglob("*")):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        group = "图表" if suffix in (".png", ".svg", ".pdf") else None
        if suffix in (".csv", ".parquet"):
            group = "结果表"
        if suffix in (".json", ".rad", ".rad-inference", ".log", ".py"):
            group = "模型与运行记录"
        if group:
            relative = path.relative_to(output).as_posix()
            groups[group].append(
                f'<li><a href="{quote(relative)}">{html.escape(relative)}</a></li>'
            )
    body = "".join(
        f"<h2>{name}</h2><ul>{''.join(links)}</ul>" for name, links in groups.items() if links
    )
    analysis_report = output / "report" / "index.html"
    if analysis_report.is_file():
        body = '<p><a href="report/index.html">打开分析报告</a></p>' + body
    (output / "results.html").write_text(
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        "<title>Radiomics 本地研究结果</title><style>body{max-width:64rem;margin:auto;"
        "padding:3rem 5vw;background:#faf8f0;color:#193d36;font:16px/1.6 system-ui}"
        "h1,h2{font-family:Georgia,serif}a{color:#176b62}li{overflow-wrap:anywhere}</style>"
        f"<h1>本地研究结果</h1><p>{html.escape(status)}</p>{body}</html>",
        encoding="utf-8",
    )


def run(commands, output, notify):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    recipe = {
        "repository": str(ROOT),
        "commands": [[portable(arg, output) for arg in step] for step in commands],
    }
    (output / "workflow.json").write_text(
        json.dumps(recipe, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output / "replay.py").write_text(REPLAY, encoding="utf-8")
    receipt = {"started": datetime.now(timezone.utc).isoformat(), "steps": [], "status": "running"}
    status = "运行中"
    try:
        with (output / "run.log").open("w", encoding="utf-8") as log:
            for i, args in enumerate(commands, 1):
                args = list(map(str, args))
                notify(f"步骤 {i}/{len(commands)} · {Path(args[1]).name}")
                proc = subprocess.Popen(
                    args,
                    cwd=ROOT,
                    env={**os.environ, "PYTHONUTF8": "1", "MPLBACKEND": "Agg"},
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                for line in proc.stdout:
                    log.write(line)
                    log.flush()
                    notify(line.rstrip())
                code = proc.wait()
                receipt["steps"].append({"step": i, "exit_code": code})
                if code:
                    raise RuntimeError(f"步骤 {i} 返回 {code}。详情见 run.log。")
        receipt["status"] = "success"
        status = "运行完成"
    except Exception as exc:
        receipt.update(status="failed", error=str(exc))
        status = "运行中断：" + str(exc)
        raise
    finally:
        receipt["finished"] = datetime.now(timezone.utc).isoformat()
        (output / "receipt.json").write_text(
            json.dumps(receipt, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        result_page(output, status)
