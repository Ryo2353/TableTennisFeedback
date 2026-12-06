# -*- coding: utf-8 -*-
"""
精度検証(12/4)の集計: 定規で測った跡の位置と、システムの着地点を1球ずつ比べる。

使い方(プロジェクトのいちばん上のフォルダで):
    python analyze_precision.py results/20261204/precision_20261204.csv results/20261204

    1つ目: 測った値の表(列: spot, ball, meas_x_mm, meas_y_mm, set_folder, n_detected, note)
           meas_x_mm, meas_y_mm は「原点(マシン側から見て左のエンドラインの角)からの値」にしておく。
    2つ目: set_folder(set_20261204_xxxxxx)が入っているフォルダ

    --after left_far,right_far   ポールに当たった後の場所(この場所とそれ以外に分けても集計する)
    --out <CSV>                  1球ごとの結果を保存する(省略すると <表の名前>_result.csv)

1球ごとの決まり:
    - 跡を測っていない球(meas が空)は、ずれの計算に入れない(「跡なし」として数える)
    - 着地点が 0 個の球は、見逃しとして数える
    - 着地点が 2 個以上の球は、測った位置に近い方を使い、「余分な検出」として別に数える
      (近い方を選ぶと、ずれが小さめに出ることがある。卒論にはこの決まりを書く)
出すもの:
    1球ごとのずれ(X、Y、距離)と、全体・場所ごと・当たる前と後の 平均・RMS・最大
"""

import argparse
import csv
import math
import os
import sys


def read_landings(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append((float(r["x_mm"]), float(r["y_mm"]), float(r["t_s"])))
    return rows


def summary(name, ds):
    if not ds:
        print(f"  {name:<18} 球なし")
        return
    mean = sum(ds) / len(ds)
    rms = math.sqrt(sum(d * d for d in ds) / len(ds))
    print(f"  {name:<18} {len(ds):>3}球  平均 {mean:6.1f}mm  RMS {rms:6.1f}mm  最大 {max(ds):6.1f}mm")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("table")
    ap.add_argument("results_dir")
    ap.add_argument("--after", default="left_far,right_far")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    after = {s.strip() for s in a.after.split(",") if s.strip()}

    rows = None
    for enc in ("utf-8-sig", "cp932"):   # Excel の「CSV UTF-8」と、ふつうの「CSV」(Shift-JIS)の両方を読む
        try:
            with open(a.table, encoding=enc) as f:
                rows = list(csv.DictReader(f))
            break
        except UnicodeDecodeError:
            continue
    if rows is None:
        sys.exit(f"[エラー] 表の文字コードが読めません: {a.table}")

    out_rows = []
    n_no_mark = n_missed = n_extra = 0
    all_d, by_spot, before_d, after_d = [], {}, [], []
    print("場所        球   測ったX   測ったY  システムX システムY   ずれX   ずれY   距離  検出 メモ")
    for r in rows:
        spot, ball = r["spot"], r["ball"]
        folder = (r.get("set_folder") or "").strip()
        mx, my = (r.get("meas_x_mm") or "").strip(), (r.get("meas_y_mm") or "").strip()
        note = (r.get("note") or "").strip()
        if not folder:
            continue   # 打っていない行
        path = os.path.join(a.results_dir, folder, "set_landings.csv")
        if not os.path.isfile(path):
            print(f"[警告] 見つかりません: {path}")
            continue
        lands = read_landings(path)
        if not mx or not my:
            n_no_mark += 1
            print(f"{spot:<10} {ball:>3}  (跡なし。ずれは計算しない) 検出 {len(lands)}  {note}")
            continue
        mx, my = float(mx), float(my)
        if len(lands) == 0:
            n_missed += 1
            print(f"{spot:<10} {ball:>3}  {mx:8.1f}  {my:8.1f}  (見逃し)  {note}")
            out_rows.append([spot, ball, mx, my, "", "", "", "", "", 0, "見逃し"])
            continue
        if len(lands) >= 2:
            n_extra += len(lands) - 1
        sx, sy, _ = min(lands, key=lambda p: (p[0] - mx) ** 2 + (p[1] - my) ** 2)
        dx, dy = sx - mx, sy - my
        d = math.hypot(dx, dy)
        all_d.append(d)
        by_spot.setdefault(spot, []).append(d)
        (after_d if spot in after else before_d).append(d)
        flag = "余分あり" if len(lands) >= 2 else ""
        print(f"{spot:<10} {ball:>3}  {mx:8.1f}  {my:8.1f}  {sx:8.1f}  {sy:8.1f}  {dx:6.1f}  {dy:6.1f}  {d:6.1f}  {len(lands):>3}  {flag} {note}")
        out_rows.append([spot, ball, mx, my, round(sx, 1), round(sy, 1), round(dx, 1), round(dy, 1),
                         round(d, 1), len(lands), flag])

    print("\n===== まとめ =====")
    summary("全体", all_d)
    for s, ds in by_spot.items():
        summary(s, ds)
    summary("当たる前", before_d)
    summary(f"当たった後({','.join(sorted(after))})", after_d)
    if all_d:
        mdx = [row[6] for row in out_rows if row[6] != ""]
        mdy = [row[7] for row in out_rows if row[7] != ""]
        print(f"  ずれの向きの平均: X {sum(mdx)/len(mdx):+.1f}mm、Y {sum(mdy)/len(mdy):+.1f}mm"
              "(0 から大きく離れていれば、全体が一方向にずれている)")
    print(f"  跡なし {n_no_mark} 球 / 見逃し {n_missed} 球 / 余分な検出 {n_extra} 個")

    out = a.out or os.path.splitext(a.table)[0] + "_result.csv"
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["spot", "ball", "meas_x_mm", "meas_y_mm", "sys_x_mm", "sys_y_mm",
                    "dx_mm", "dy_mm", "dist_mm", "n_detected", "flag"])
        w.writerows(out_rows)
    print(f"\n1球ごとの結果を保存しました: {out}")


if __name__ == "__main__":
    main()