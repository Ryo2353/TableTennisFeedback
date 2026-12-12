# -*- coding: utf-8 -*-
"""
見逃しの原因を探すための確認用スクリプト(12/8)。

1回の録画フォルダ(rec01 など)の camera_a / camera_b の detections.json を読んで、
- 各カメラで球が検出された「続いている区間」を一覧にする
- 指定した時刻の前後で、どちらのカメラが・いつから検出できなくなったかを並べる

使い方(プロジェクトのいちばん上のフォルダで):
    python diag_detect.py data\\captures\\20261208_205545\\rec01
    python diag_detect.py data\\captures\\20261208_205545\\rec01 --at 8.04 9.55

--at には、追跡の表の「終わり(秒)」など、軌道が途切れた時刻を入れる。
時刻は delta(最初のコマからのコマ数)/ FPS で出す(追跡の表と同じ数え方)。
"""
import argparse
import json
import os

FPS = 227.0
GAP = 3  # これ以上コマが空いたら、別の区間として分ける


def load(rec_dir, cam):
    path = os.path.join(rec_dir, cam, "detections.json")
    with open(path, encoding="utf-8") as f:
        dets = json.load(f)
    out = []
    for d in dets:
        k = d["delta"] if d.get("delta") is not None else d["frame_num"]
        out.append((k, d))
    out.sort(key=lambda x: x[0])
    return out


def segments(dets):
    segs = []
    for k, d in dets:
        if segs and k - segs[-1][-1][0] <= GAP:
            segs[-1].append((k, d))
        else:
            segs.append([(k, d)])
    return segs


def show_segments(name, dets):
    print(f"\n===== {name}: 検出 {len(dets)} コマ =====")
    print("  始め(秒)  終わり(秒)  コマ数  面積(中央)  丸さ(中央)  u の範囲      v の範囲")
    for s in segments(dets):
        ks = [k for k, _ in s]
        areas = sorted(d["area"] for _, d in s)
        circs = sorted(d["circularity"] for _, d in s)
        us = [d["u"] for _, d in s]
        vs = [d["v"] for _, d in s]
        print(f"  {ks[0]/FPS:8.2f}  {ks[-1]/FPS:9.2f}  {len(s):6d}  {areas[len(areas)//2]:9.0f}  "
              f"{circs[len(circs)//2]:9.2f}  {min(us):5.0f}〜{max(us):5.0f}  {min(vs):5.0f}〜{max(vs):5.0f}")


def show_around(t, a, b, span=0.15):
    print(f"\n----- {t:.2f} 秒の前後 {span} 秒(1行 = 1コマ。- は検出なし) -----")
    da = {k: d for k, d in a}
    db = {k: d for k, d in b}
    k0, k1 = int((t - span) * FPS), int((t + span) * FPS)
    print("   秒      カメラA(u, v, 面積, 丸さ)          カメラB(u, v, 面積, 丸さ)")
    for k in range(k0, k1 + 1):
        if k not in da and k not in db:
            continue
        fa = (f"{da[k]['u']:6.0f} {da[k]['v']:6.0f} {da[k]['area']:6.0f} {da[k]['circularity']:4.2f}"
              if k in da else f"{'-':>27}")
        fb = (f"{db[k]['u']:6.0f} {db[k]['v']:6.0f} {db[k]['area']:6.0f} {db[k]['circularity']:4.2f}"
              if k in db else f"{'-':>27}")
        print(f"  {k/FPS:6.3f}   {fa}      {fb}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("rec_dir")
    p.add_argument("--at", type=float, nargs="*", default=[], help="前後を詳しく見る時刻(秒)")
    a = p.parse_args()
    da = load(a.rec_dir, "camera_a")
    db = load(a.rec_dir, "camera_b")
    show_segments("カメラA", da)
    show_segments("カメラB", db)
    for t in a.at:
        show_around(t, da, db)


if __name__ == "__main__":
    main()