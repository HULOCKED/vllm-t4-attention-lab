"""Paste the complete file into one Colab Python cell."""

from google.colab import files
from pathlib import Path
import hashlib
import io
import json
import signal
import subprocess
import tempfile
import zipfile

python_path = Path("/content/vllm-env/bin/python")
backup_root = Path("/content/gdrive/MyDrive/vllm_project_backup")
if not python_path.is_file() or not backup_root.is_dir():
    raise RuntimeError("请确认 vLLM 环境和云盘仍然可用；本单元格不会重装环境。")

print("请选择 cloud 文件夹中的 attention_clean_repeat_bundle.zip")
uploaded = files.upload()
if len(uploaded) != 1:
    raise RuntimeError("请只上传一个 ZIP。")
name, data = next(iter(uploaded.items()))
expected = "79b7ed5242484a19f06722fec343db8a0912bdf39457d4caa8a7124a3f378dc3"
if hashlib.sha256(data).hexdigest() != expected:
    raise RuntimeError("上传包版本不一致，请选择本次提供的文件。")

code_root = Path(tempfile.mkdtemp(prefix="attention_clean_repeat_code_", dir="/content"))
with zipfile.ZipFile(io.BytesIO(data)) as z:
    manifest = json.loads(z.read("bundle_manifest.json"))
    if set(z.namelist()) != set(manifest["files"]) | {"bundle_manifest.json"}:
        raise RuntimeError("包内文件清单不一致。")
    for relative, expected_hash in manifest["files"].items():
        path = Path(relative)
        if path.is_absolute() or ".." in path.parts:
            raise RuntimeError("包内路径不符合预期。")
        content = z.read(relative)
        if hashlib.sha256(content).hexdigest() != expected_hash:
            raise RuntimeError(f"文件校验失败：{relative}")
        compile(content.decode("utf-8"), relative, "exec")
        destination = code_root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(content)

print("上传包、内部清单和语法检查：PASS")
print("开始：8 组 GPU 探针 → 清理版 A/B/A → 自动备份和导出。", flush=True)
process = subprocess.Popen(
    [str(python_path), "-u", str(code_root / manifest["entrypoint"]),
     "--output-root", str(backup_root), "--rounds", "4"],
    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
)
exported = exported_hash = None
try:
    for line in process.stdout:
        print(line, end="", flush=True)
        if line.startswith("export_zip: "):
            exported = Path(line.split(": ", 1)[1].strip())
        elif line.startswith("export_zip_sha256: "):
            exported_hash = line.split(": ", 1)[1].strip()
    return_code = process.wait()
except KeyboardInterrupt:
    print("\n正在通知脚本停止服务、还原源码并保存结果……", flush=True)
    if process.poll() is None:
        process.send_signal(signal.SIGINT)
        process.wait(timeout=60)
    raise

if exported is None:
    raise RuntimeError(f"未获得导出包，退出码 {process.returncode}。请提供上方报错。")
if not exported.resolve().is_relative_to((backup_root / "exports").resolve()):
    raise RuntimeError("导出文件位置不符合预期。")
if not exported_hash or hashlib.sha256(exported.read_bytes()).hexdigest() != exported_hash:
    raise RuntimeError("导出包校验失败。")

with zipfile.ZipFile(exported) as z:
    reports = [n for n in z.namelist() if n.endswith("/report.json")]
    if len(reports) != 1:
        raise RuntimeError("没有找到唯一的最终报告。")
    report = json.loads(z.read(reports[0]))

print("\n原始数据包校验通过，开始下载；请保留该 ZIP。")
files.download(str(exported))
if return_code != 0 or report["status"] != "PASS" or not report["source_restored"]:
    raise RuntimeError("本轮未完全通过。请提供报错、源码还原状态，并保留刚下载的诊断包。")
if report["candidate_sha256"] != manifest["clean_source_sha256"]:
    raise RuntimeError("最终报告的候选版本与上传包不一致。")
print("清理版复测执行完成，报告和原始数据已保存。")
