"""Run local analysis commands and retain an editable recipe and linked results."""

import html
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

if __package__:
    from .workspace import describe, next_step, population, read_json, save_progress, step_name
else:
    from workspace import describe, next_step, population, read_json, save_progress, step_name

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
        if suffix in (".csv", ".parquet", ".xlsx"):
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
    receipt = read_json(output / "receipt.json")
    recipe = read_json(output / "workflow.json")
    steps = []
    for item, args in zip(receipt.get("activity", []), recipe.get("commands", [])):
        command = html.escape(json.dumps(args, ensure_ascii=False, indent=2))
        steps.append(
            f"<details><summary>{html.escape(item['name'])} · "
            f"{html.escape(describe(item['population']))}</summary>"
            f"<pre>{command}</pre></details>"
        )
    summary = (
        f"<p>{html.escape(next_step(output, receipt.get('status')))}</p>"
        '<p><a href="workflow.json">参数与输入</a> · <a href="replay.py">Python 复现代码</a>'
        ' · <a href="run.log">运行日志</a></p>' + "".join(steps)
    )
    (output / "results.html").write_text(
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        "<title>Radiomics 本地研究结果</title><style>body{max-width:64rem;margin:auto;"
        "padding:3rem 5vw;background:#faf8f0;color:#193d36;font:16px/1.6 system-ui}"
        "h1,h2{font-family:Georgia,serif}a{color:#176b62}li{overflow-wrap:anywhere}</style>"
        "<style>details{border-top:1px solid #d8e2dc;padding:10px 0}summary{cursor:pointer}"
        "pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#fff;padding:1em}</style>"
        f"<h1>本地研究结果</h1><p>{html.escape(status)}</p>{summary}{body}</html>",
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
    receipt = {
        "started": datetime.now(timezone.utc).isoformat(),
        "steps": [],
        "activity": [],
        "status": "running",
    }
    save_progress(output / "receipt.json", receipt)
    status = "运行中"
    try:
        with (output / "run.log").open("w", encoding="utf-8") as log:
            for i, args in enumerate(commands, 1):
                args = list(map(str, args))
                title = step_name(args)
                notify(f"步骤 {i}/{len(commands)} · {title}")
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
                flow = population(output)
                receipt["activity"].append(dict(name=title, population=flow))
                save_progress(output / "receipt.json", receipt)
                if flow:
                    notify(describe(flow))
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
        save_progress(output / "receipt.json", receipt)
        result_page(output, status)
