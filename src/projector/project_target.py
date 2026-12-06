# -*- coding: utf-8 -*-
"""
セット中に、的の丸だけをプロジェクターで台に映し続ける。

撮影(capture_live_detect.py)とは別のウィンドウで動かす。撮影のコードには手を入れない。
セットが終わってヒートマップが映ると、その上に重なる。ヒートマップを閉じると、また的が見える。

使い方(プロジェクトのいちばん上のフォルダで、撮影とは別のターミナルで):
    python src/projector/project_target.py --hand right --transform results/YYYYMMDD/projector_transform.npz

指定するもの:
    --hand        right(右利き)/ left(左利き)。的を置く角が変わる
    --transform   projector_align.py で作った projector_transform.npz
    --target-r    的の丸の半径(mm)。省略すると project_heatmap.py の仮の値(150)
    --target-x, --target-y  的の中心を数字(mm)で決める(両方そろえて)。指定すると自動の位置より優先
    --table       台の名前(src/table_config.py)。省略すると今の設定
    --save out.png  映す画像をファイルにも保存する(位置の確認用)
    --style       的の見せ方。検出への影響を比べるため、切り替えられるようにしてある
                    line  白に近い灰色の線だけ(省略したとき。ヒートマップに描く的と同じ)
                    red   赤で塗りつぶす
                    dark  暗い灰色で塗り、ふちは線
                    white 白で塗りつぶす(いちばん明るい。的の上の球が検出できるか必ず確かめる)
                  ヒートマップに描く的は、どれを選んでも線のまま(下の着地点が隠れないように)。

的の位置と色・太さは project_heatmap.py の target_center / draw_target と同じものを使うので、
ヒートマップに描く的と、セット中に映す的は必ず同じ場所になる。

キー操作: Esc または q で終了
"""

import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from table_config import get_table
from project_heatmap import TARGET_R, draw_target, target_center

WINDOW = "target"

# --style の塗りの色(BGR)。None は塗らない
FILL_BGR = {
    "line": None,
    "red": (0, 0, 255),
    "dark": (70, 70, 70),
    "white": (255, 255, 255),
}


def main():
    ap = argparse.ArgumentParser(description="セット中に的の丸を映し続ける")
    ap.add_argument("--hand", choices=["right", "left"], required=True, help="打つ人の利き手")
    ap.add_argument("--transform", required=True, help="projector_transform.npz")
    ap.add_argument("--target-r", type=float, default=TARGET_R, help="的の丸の半径(mm)")
    ap.add_argument("--table", default=None, help="台の名前(src/table_config.py)")
    ap.add_argument("--save", default=None, help="映す画像を保存する")
    ap.add_argument("--target-x", type=float, default=None, help="的の中心 X(mm)。--target-y と一緒に")
    ap.add_argument("--target-y", type=float, default=None, help="的の中心 Y(mm)。--target-x と一緒に")
    ap.add_argument("--style", choices=list(FILL_BGR), default="line", help="的の見せ方(line / red / dark / white)")
    a = ap.parse_args()

    table_w, table_l = (int(v) for v in get_table(a.table)[:2])
    table_img = np.zeros((table_l, table_w, 3), np.uint8)
    if (a.target_x is None) != (a.target_y is None):
        ap.error("--target-x と --target-y は両方そろえて指定してください")
    if a.target_x is not None:
        cx, cy = a.target_x, a.target_y
    else:
        cx, cy = target_center(a.hand, table_w, table_l)
    fill = FILL_BGR[a.style]
    if fill is not None:
        cv2.circle(table_img, (int(round(cx)), int(round(cy))), int(round(a.target_r)), fill, -1)
    if a.style in ("line", "dark"):   # red と white は塗りだけ。line と dark はふちに線を描く
        draw_target(table_img, a.hand, a.target_r, (cx, cy))
    print(f"的: 中心 X={cx:.0f}mm, Y={cy:.0f}mm、半径 {a.target_r:.0f}mm(利き手 {a.hand}、見せ方 {a.style})")

    tf = np.load(a.transform)
    H = tf["H"]
    w, h = (int(v) for v in tf["size"])
    sx, sy = (int(v) for v in tf["screen_pos"])
    proj_img = cv2.warpPerspective(table_img, H, (w, h), flags=cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    if a.save:
        os.makedirs(os.path.dirname(os.path.abspath(a.save)), exist_ok=True)
        cv2.imwrite(a.save, proj_img)
        print(f"保存しました: {a.save}")

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.moveWindow(WINDOW, sx, sy)
    cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    cv2.imshow(WINDOW, proj_img)
    print("的を映しています(Esc または q で終了)")
    while True:
        k = cv2.waitKey(50) & 0xFF
        if k in (27, ord("q")):
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()