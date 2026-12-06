# -*- coding: utf-8 -*-
"""
1セットの着地点から「偏り」を出す(偏りの基準を決めるための下調べ用)。

使い方(プロジェクトのいちばん上のフォルダで):
    python analyze_bias.py results/20261205/<フォルダ>/set_landings.csv --target-x 762.5 --target-y 454.5

    --target-x, --target-y  そのセットの的の中心(台の座標 mm)。12/5 は 762.5, 454.5
    --target-r 150          的の半径(mm)
    --center-r 190          平均がここまで的の中心に近ければ「真ん中」(的の半径+球の直径。案)
    --scatter 150           平均からの距離の中央値がこれより大きければ「散らばっていた」(案)
    --margin 0              向きの境目の猶予(度)。表示するだけで、判定には使わない

向きは「打つ人から見た向き」で出す。
    台の座標は、原点がマシン側から見て左のエンドラインの角、X は右へ、Y はネットへ増える。
    打つ人はネットの向こうからマシン側を向いているので、
      打つ人の左 = X が大きい方、右 = X が小さい方、奥 = Y が小さい方(マシン側)、手前 = Y が大きい方(ネット側)。
"""

import argparse
import csv
import math
import statistics

LABELS = ["右", "右奥", "奥", "左奥", "左", "左手前", "手前", "右手前"]   # 0度=右、反時計回りに45度ずつ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--target-x", type=float, required=True)
    ap.add_argument("--target-y", type=float, required=True)
    ap.add_argument("--target-r", type=float, default=150.0)
    ap.add_argument("--center-r", type=float, default=190.0)
    ap.add_argument("--scatter", type=float, default=150.0)
    ap.add_argument("--margin", type=float, default=0.0)
    a = ap.parse_args()

    pts = []
    with open(a.csv, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            pts.append((float(r["x_mm"]), float(r["y_mm"])))
    n = len(pts)
    if n == 0:
        print("着地点がありません")
        return

    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    # 打つ人から見た向き: 右 = -X、奥 = -Y
    right = -(mx - a.target_x)
    back = -(my - a.target_y)
    dist = math.hypot(right, back)
    ang = math.degrees(math.atan2(back, right)) % 360
    sector = int(((ang + 22.5) % 360) // 45)
    # 境目からの近さ(境目は 22.5 + 45k 度)
    to_edge = min(abs(((ang - 22.5) % 45)), 45 - abs(((ang - 22.5) % 45)))

    d_from_mean = [math.hypot(x - mx, y - my) for x, y in pts]
    spread = statistics.median(d_from_mean)
    inside = sum(1 for x, y in pts if math.hypot(x - a.target_x, y - a.target_y) <= a.target_r)

    print(f"着地点 {n} 個(的の中に入った球 {inside} 個 = {100*inside/n:.0f}%)")
    print(f"平均の位置: X={mx:.0f}mm, Y={my:.0f}mm")
    print(f"的の中心からのずれ(打つ人から見て): 右に {right:+.0f}mm、奥に {back:+.0f}mm → 距離 {dist:.0f}mm、向き {ang:.0f}度")
    print(f"  8つの向きでは: {LABELS[sector]}(境目まで {to_edge:.0f}度"
          + (f"。猶予 {a.margin:.0f}度の内側なので、隣の向きも正解になる)" if to_edge <= a.margin else ")"))
    print(f"ばらつき(平均からの距離の中央値): {spread:.0f}mm")
    print()
    print("案の基準を当てはめると:")
    is_center = dist <= a.center_r
    is_scatter = spread > a.scatter
    print(f"  真ん中(平均が中心から {a.center_r:.0f}mm 以内): {'はい' if is_center else 'いいえ'}")
    print(f"  散らばっていた(中央値 > {a.scatter:.0f}mm): {'はい' if is_scatter else 'いいえ'}")
    if is_center and is_scatter:
        print("  → 真ん中と散らばりの両方に当てはまる(どちらを正解にするか決める必要がある)")
    elif is_center:
        print("  → 正解は「真ん中」")
    elif is_scatter:
        print(f"  → 正解は「散らばっていた」(向きだけなら {LABELS[sector]})")
    else:
        print(f"  → 正解は「{LABELS[sector]}」")


if __name__ == "__main__":
    main()