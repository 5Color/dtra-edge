"""화면 속 판별 구역(ROI) — 카메라 화면에서 '픽업 자리'만 보고 판별한다.

담당: D (승준, @5Color). 이슈 #33.

- 물체에 대한 가정이 아니라 '어디를 볼지'를 정하는 것이다. 구역 밖에서 사람이 지나가도 판별에 섞이지 않는다.
- 구역은 카메라마다 robot_state/roi_cam<번호>.json 에 저장한다 (현장마다 달라서 Git 에 올리지 않음).
- 등록(enroll_cups)·패널(cam_panel)·구동(run_dtra_arm --see)이 같은 구역을 쓴다.
  ⚠️ 구역을 바꾸면 판별기 입력이 달라지므로 컵을 다시 등록해야 한다.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

ROI_DIR = Path("robot_state")
Roi = Tuple[float, float, float, float]      # (x0, y0, x1, y1), 화면 비율 0~1
MIN_SIZE = 0.08                              # 너무 작은 구역은 거절 (화면의 8% 미만)


def roi_path(cam_index: int, zone: str = "") -> Path:
    z = str(zone or "").strip()
    if z:
        return ROI_DIR / f"roi_cam{int(cam_index)}_{z}.json"
    return ROI_DIR / f"roi_cam{int(cam_index)}.json"


def normalize(roi) -> Optional[Roi]:
    if roi is None:
        return None
    x0, y0, x1, y1 = (float(v) for v in roi)
    x0, x1 = sorted((min(max(x0, 0.0), 1.0), min(max(x1, 0.0), 1.0)))
    y0, y1 = sorted((min(max(y0, 0.0), 1.0), min(max(y1, 0.0), 1.0)))
    if x1 - x0 < MIN_SIZE or y1 - y0 < MIN_SIZE:
        raise ValueError(f"판별 구역이 너무 작습니다 (가로·세로 각각 화면의 {MIN_SIZE * 100:.0f}% 이상)")
    return (x0, y0, x1, y1)


def load_roi(cam_index: int, zone: str = "") -> Optional[Roi]:
    p = roi_path(cam_index, zone=zone)
    if not p.exists():
        return None
    try:
        return normalize(json.loads(p.read_text(encoding="utf-8"))["roi"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def save_roi(cam_index: int, roi, zone: str = "") -> Optional[Roi]:
    """roi=None 이면 구역 해제 (화면 전체)."""
    p = roi_path(cam_index, zone=zone)
    r = normalize(roi)
    if r is None:
        p.unlink(missing_ok=True)
        return None
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f"{p.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps({"roi": list(r)}), encoding="utf-8")
    os.replace(tmp, p)
    return r


def to_px(roi: Optional[Roi], w: int, h: int) -> Tuple[int, int, int, int]:
    if roi is None:
        return 0, 0, w, h
    x0, y0, x1, y1 = roi
    return int(round(x0 * w)), int(round(y0 * h)), max(int(round(x1 * w)), 1), max(int(round(y1 * h)), 1)


def crop(frame: np.ndarray, roi: Optional[Roi]) -> Tuple[np.ndarray, Tuple[int, int]]:
    """구역만 잘라 낸 화면과, 원래 화면에서의 왼쪽 위 좌표."""
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = to_px(roi, w, h)
    return frame[y0:y1, x0:x1], (x0, y0)


class RoiCamera:
    """카메라를 감싸서 read() 가 구역만 잘라 돌려준다 (등록·구동에서 그대로 끼워 씀)."""

    def __init__(self, cam, roi: Optional[Roi]):
        self.cam, self.roi = cam, roi

    def read(self):
        ok, f = self.cam.read()
        if not ok or f is None or self.roi is None:
            return ok, f
        c, _ = crop(f, self.roi)
        return True, np.ascontiguousarray(c)

    def release(self) -> None:
        self.cam.release()

    def __getattr__(self, name):           # mode 등 원래 카메라 속성 (가짜 카메라 연습용)
        return getattr(self.cam, name)
