"""最终自检：运行修正核验与单元测试，保存返回码和输出。"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "runs" / "final_checks"
OUT.mkdir(parents=True, exist_ok=True)


def run(args):
    proc = subprocess.run(args, cwd=ROOT, capture_output=True, text=True,
                          encoding="utf-8", errors="replace")
    return {
        "command": " ".join(args[1:]),
        "returncode": proc.returncode,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
    }


def main():
    checks = {
        "verify_fixes": run([sys.executable, "-X", "utf8", "scripts/verify_fixes.py"]),
        "unit_tests": run([sys.executable, "-X", "utf8", "-m", "unittest",
                           "discover", "-s", "tests", "-v"]),
    }
    report = {
        "ok": all(item["returncode"] == 0 for item in checks.values()),
        "checks": checks,
    }
    (OUT / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    for name, item in checks.items():
        print(f"--- {name}: returncode={item['returncode']} ---")
        print(item["stdout"])
        if item["stderr"]:
            print(item["stderr"])
    print("final_checks ok =", report["ok"])
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
