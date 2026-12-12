# -*- coding: utf-8 -*-
"""
家での確認用: プロジェクターの代わりに、PC の画面に台を映すための projector_transform.npz を作る。
本物の位置合わせ(projector_align.py)の代わりではない。リポジトリには入れなくてよい。

使い方(プロジェクトのいちばん上のフォルダで):
    python make_screen_transform.py --table lab_print --out results/test_screen/projector_transform.npz
"""
import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.getcwd(), "src"))
from table_config import get_table

ap = argparse.ArgumentParser()
ap.add_argument("--table", default=None)
ap.add_argument("--width", type=int, default=1280)
ap.add_argument("--height", type=int, default=720)
ap.add_argument("--out", default="results/test_screen/projector_transform.npz")
a = ap.parse_args()

tw, tl = get_table(a.table)[:2]
s = min((a.width - 40) / tw, (a.height - 40) / tl)    # 台全体が画面に収まる倍率
ox, oy = (a.width - tw * s) / 2, (a.height - tl * s) / 2
src = np.float32([[0, 0], [tw, 0], [tw, tl], [0, tl]])
dst = np.float32([[ox, oy], [ox + tw * s, oy], [ox + tw * s, oy + tl * s], [ox, oy + tl * s]])
H = cv2.getPerspectiveTransform(src, dst)
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
np.savez(a.out, H=H, size=np.array([a.width, a.height]), screen_pos=np.array([0, 0]))
print(f"保存しました: {a.out}(台 {tw:.0f}×{tl:.0f}mm を {a.width}×{a.height} の画面に)")