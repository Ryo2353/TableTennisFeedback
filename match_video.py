# -*- coding: utf-8 -*-
"""
動画で数えた「台に落ちた球」と、システムの着地点を、時刻で1球ずつ突き合わせる(12/5 の50球用)。

使い方(プロジェクトのいちばん上のフォルダで):
    python match_video.py video_log_20261205.csv results/20261205/<フォルダ> --sync-video 3.20

    1つ目: 動画を見て書いた表(列: ball, video_s, on_table, note)
           video_s  … 打ち返した球が台で最初に弾んだ(または台の外に落ちた)瞬間の、動画の時刻(秒)
           on_table … 台の上に落ちたら 1、台の外・ネット・空振りなら 0
    2つ目: その回の結果のフォルダ(set_landings.csv と recXX_tracks.csv が入っている所)
    --sync-video  動画で、マシンから最初の球が出た瞬間の時刻(秒)
    --sync-sys    システムで、マシンの最初の球の軌道が始まった時刻(秒)。省略すると、
                  録画の軌道の表(recXX_tracks.csv)で一番早く始まった軌道の時刻を使う
    --tol 0.3     この秒数以内なら同じ球とみなす

出すもの: 正しく検出 / 見逃し(台に落ちたのに着地点なし) / 余分な検出(対応する球がない着地点)
時刻は着地点ではなく、マシンの最初の球で合わせる(確かめたいもので合わせると、突き合わせが甘くなるため)。
"""
import argparse, csv, glob, os, sys

# 着地点の t_s と同じ「秒」にするため、landings_from_tracks.py の FPS をそのまま使う
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src", "triangulation"))
try:
    from landings_from_tracks import FPS
except Exception:
    FPS = 227.0   # 12/7 時点の landings_from_tracks.py の値


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("set_dir")
    ap.add_argument("--sync-video", type=float, required=True)
    ap.add_argument("--sync-sys", type=float, default=None)
    ap.add_argument("--tol", type=float, default=0.3)
    a = ap.parse_args()

    rows = None
    for enc in ("utf-8-sig", "cp932"):
        try:
            with open(a.log, encoding=enc) as f:
                rows = list(csv.DictReader(f))
            break
        except UnicodeDecodeError:
            continue
    balls = [(r["ball"], float(r["video_s"]), r.get("on_table", "").strip() == "1", r.get("note", ""))
             for r in rows if (r.get("video_s") or "").strip()]

    lands = []
    with open(os.path.join(a.set_dir, "set_landings.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            lands.append((float(r["t_s"]), float(r["x_mm"]), float(r["y_mm"])))

    sync_sys = a.sync_sys
    if sync_sys is None:
        # 軌道の表の delta(コマ番号)を FPS で割ると、着地点の t_s と同じ「秒」になる
        starts = []
        for p in glob.glob(os.path.join(a.set_dir, "rec*_tracks.csv")):
            if p.endswith("_landings.csv"):
                continue
            with open(p, encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    starts.append(int(r["delta"]) / FPS)
        if not starts:
            raise SystemExit("軌道の表が見つかりませんでした。--sync-sys を指定してください")
        sync_sys = min(starts)
        print(f"[情報] システムのマシンの最初の球: {sync_sys:.2f} 秒(軌道の表で一番早い時刻)")
    offset = sync_sys - a.sync_video
    print(f"[情報] 動画の時刻 + {offset:+.2f} 秒 = システムの時刻\n")

    used = set()
    ok = miss = out_ok = out_bad = 0
    print(" 球  動画(秒)  システム換算  台  → 結果")
    for b, vs, on, note in balls:
        t = vs + offset
        cand = [(abs(lt - t), i) for i, (lt, _, _) in enumerate(lands) if i not in used and abs(lt - t) <= a.tol]
        if on:
            if cand:
                d, i = min(cand); used.add(i); ok += 1
                res = f"検出 ({lands[i][0]:.2f}秒、ずれ {d:.2f}秒、X={lands[i][1]:.0f} Y={lands[i][2]:.0f})"
            else:
                miss += 1; res = "見逃し"
        else:
            if cand:
                d, i = min(cand); used.add(i); out_bad += 1
                res = f"台の外なのに着地点あり ({lands[i][0]:.2f}秒)"
            else:
                out_ok += 1; res = "台の外(着地点なし。正しい)"
        print(f"{b:>3}  {vs:8.2f}  {t:10.2f}   {'中' if on else '外'}  → {res}  {note}")
    extra = [lands[i] for i in range(len(lands)) if i not in used]
    for lt, x, y in extra:
        print(f"      余分な検出: {lt:.2f}秒 X={x:.0f} Y={y:.0f}(動画に対応する球なし)")

    n_on = sum(1 for _, _, on, _ in balls if on)
    print("\n===== まとめ =====")
    print(f"  台に落ちた球 {n_on} 球のうち 検出 {ok} 球 / 見逃し {miss} 球")
    print(f"  台の外の球 {out_ok + out_bad} 球のうち 着地点が出てしまった {out_bad} 球")
    print(f"  余分な検出(対応する球なし) {len(extra)} 個")


if __name__ == "__main__":
    main()