"""从pytest的临时JUnit报告提取去路径测光真值指标。"""

from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--junit", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    metrics = []
    for item in ET.parse(args.junit).getroot().iter("property"):
        if item.attrib.get("name") in {"noise_validation", "growth_validation"}:
            metrics.append({"test": item.attrib["name"], **json.loads(item.attrib["value"])})
    if len(metrics) != 4:
        raise ValueError("缺少独立 / 相关噪声和固定形状的完整验收指标")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
