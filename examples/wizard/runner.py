"""Run local analysis commands and retain an editable recipe and linked results."""

import html
import json
import os
import subprocess
import sys
import threading
from concurrent.futures import CancelledError
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

if __package__:
    from .workspace import describe, next_step, population, read_json, save_progress, step_name
else:
    from workspace import describe, next_step, population, read_json, save_progress, step_name

ROOT = Path(__file__).resolve().parents[2]


def portable(value, output, inputs):
    """Encode exactly one argument, leaving literal strings and paths untouched."""
    value = str(value)
    if value == sys.executable:
        return "{python}"
    flag, equals, candidate = value.partition("=")
    prefix = ""
    if flag.startswith("--") and equals:
        prefix, value = flag + equals, candidate
    path = Path(value)
    if path.is_absolute():
        for base, tag in ((output, "{output}"), (ROOT, "{repo}"), (output.parent, "{project}")):
            try:
                suffix = path.resolve().relative_to(base).as_posix()
            except ValueError:
                continue
            return prefix + tag + ("/" + suffix if suffix != "." else "")
        slot = inputs.setdefault(path, len(inputs) + 1)
        return prefix + "{input:" + str(slot) + "}"
    return prefix + value


def make_recipe(commands, output):
    inputs = {}
    encoded, positions = [], []
    for step in commands:
        args = [portable(arg, output, inputs) for arg in step]
        encoded.append(args)
        positions.append([i for i, (a, b) in enumerate(zip(step, args)) if str(a) != b])
    return dict(
        schema="radiomics.wizard.workflow.v2",
        commands=encoded,
        substitute=positions,
        input_count=len(inputs),
    )


REPLAY = '''"""Repeat a trusted local workflow into a fresh output directory."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("output", type=Path)
parser.add_argument("--repo", type=Path, default=Path.cwd(), help="Checkout or desktop kit")
parser.add_argument("--input", type=Path, action="append", default=[],
                    help="External data paths in {input:1}, {input:2}, ... order")
args = parser.parse_args()
recipe_path = Path(__file__).resolve().with_name("workflow.json")
recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
if recipe.get("schema") != "radiomics.wizard.workflow.v2":
    parser.error("Unsupported workflow")
if len(args.input) != recipe["input_count"]:
    parser.error(f'Provide {recipe["input_count"]} external path(s) with --input, in slot order')
root = args.repo.resolve()
out = args.output.resolve()
locations = {"{repo}": root, "{output}": out, "{project}": recipe_path.parent.parent}
for i, path in enumerate(args.input,1):
    locations["{input:" + str(i) + "}"] = path.resolve(strict=True)


def expand(value):
    # Match one leading token once. Paths and column names can contain braces.
    if value == "{python}":
        return sys.executable
    prefix = ""
    if value.startswith("--") and "=" in value:
        flag, value = value.split("=",1)
        prefix = flag + "="
    token, _, suffix = value.partition("/")
    base = locations[token]
    resolved = (base / suffix).resolve()
    if not resolved.is_relative_to(base):
        raise ValueError("A relative argument escaped its declared base")
    return prefix + str(resolved)


commands = []
if len(recipe["commands"]) != len(recipe["substitute"]):
    parser.error("Invalid command count")
for step, positions in zip(recipe["commands"],recipe["substitute"]):
    commands.append([expand(arg) if i in positions else arg for i,arg in enumerate(step)])
out.mkdir(parents=True, exist_ok=False)
for command in commands:
    env = {**os.environ, "PYTHONUTF8": "1", "MPLBACKEND": "Agg"}
    subprocess.run(command, cwd=root, env=env, check=True)
'''


def _watch(proc, cancel, done):
    """Interrupt even a completely silent worker blocked in a native call."""
    while not done.wait(0.05):
        if cancel.is_set():
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
            return


def _step(args, log, notify, cancel):
    with subprocess.Popen(
        args,
        cwd=ROOT,
        env={**os.environ, "PYTHONUTF8": "1", "MPLBACKEND": "Agg"},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    ) as proc:
        done = threading.Event()
        watcher = threading.Thread(target=_watch, args=(proc, cancel, done), daemon=True)
        watcher.start()
        try:
            for line in proc.stdout:
                log.write(line)
                log.flush()
                notify(line.rstrip())
            return proc.wait()
        except BaseException:
            if proc.poll() is None:
                proc.kill()
            raise
        finally:
            done.set()
            watcher.join()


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
    if analysis_report.is_file() and status == "运行完成":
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
    if recipe.get("input_count"):
        summary += (
            "<p>重放时按外部输入槽位的编号顺序逐一传入 <code>--input 路径</code>。"
            "使用 <code>--repo</code> 指定仓库或桌面套件目录。</p>"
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


def run(commands, output, notify, *, cancel=None):
    cancel = cancel if cancel is not None else threading.Event()
    output = Path(output).resolve()
    commands = [list(map(str, step)) for step in commands]
    recipe = make_recipe(commands, output)
    output.mkdir(parents=True, exist_ok=False)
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
                if cancel.is_set():
                    raise CancelledError()
                title = step_name(args)
                notify(f"步骤 {i}/{len(commands)} · {title}")
                if cancel.is_set():
                    raise CancelledError()
                code = _step(args, log, notify, cancel)
                receipt["steps"].append({"step": i, "exit_code": code})
                if cancel.is_set():
                    receipt["activity"].append(dict(name=title, population={}))
                    raise CancelledError()
                flow = population(output)
                receipt["activity"].append(dict(name=title, population=flow))
                save_progress(output / "receipt.json", receipt)
                if flow:
                    notify(describe(flow))
                if code:
                    raise RuntimeError(f"步骤 {i} 返回 {code}。详情见 run.log。")
        receipt["status"] = "success"
        status = "运行完成"
    except CancelledError:
        receipt["status"] = "cancelled"
        status = "已取消，已保留部分文件和日志。"
        raise
    except Exception as exc:
        receipt.update(status="failed", error=str(exc))
        status = "运行中断：" + str(exc)
        raise
    finally:
        receipt["finished"] = datetime.now(timezone.utc).isoformat()
        save_progress(output / "receipt.json", receipt)
        result_page(output, status)
