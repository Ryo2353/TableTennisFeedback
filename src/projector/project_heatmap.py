# -*- coding: utf-8 -*-
"""
着地点のヒートマップを、プロジェクターで卓球台の上に映す。

    着地点(CSV) → 卓球台座標(mm)で密度を計算 → 黒背景の画像にする
    → projector_transform.npz の変換で、プロジェクターの画面に合わせてゆがめる → 全画面表示

黒は光らないので、台の上には「着地が多かった場所」だけが光って見える。
色は1つの色相(オレンジ)の明るさで多い/少ないを表す(多いほど明るい)。

使い方:
    python project_heatmap.py <着地点CSV> --transform results\\YYYYMMDD\\projector_transform.npz

    <着地点CSV> は x_mm, y_mm の列があるもの(run_all.py の all_landings.csv と同じ形)

オプション:
    --bandwidth 60     1点をどのくらいの広さにぼかすか(mm)。点が少ないときは大きめが見やすい
    --points           着地点そのものを白い小さな丸で重ねて映す
    --outline          台の計測範囲の枠を薄く映す(位置合わせの確認用)
    --save out.png     映す画像をファイルにも保存する(家での確認用)
    --no-show          画面に映さない(--save と組み合わせて、家で画像だけ作るとき)
                       このときは --transform を省略でき、台の座標のままの画像だけを保存する
    --table half       台の名前(src/table_config.py)。省略すると今の設定
    --test-pattern     ヒートマップの代わりに、位置確認用の目盛り(10cmごとの格子と数字)を映す。
                       着地点CSVは要らない。物差しで「X=50cmの線が、原点角から50cmの所に
                       映っているか」を確かめる。
                       例: python project_heatmap.py --test-pattern --transform results\\YYYYMMDD\\projector_transform.npz
    --compare <CSV>    前のセット(同じ人の1セット目)の着地点を、青い線(等高線)で重ねられるようにする。
                       今のセットはオレンジの塗りのまま。
                       12/9 変更: 最初は今のセットだけを映し、c キーで前のセットの線を重ねる/消す。
    --hand right       的の丸も描く(right=右利き / left=左利き)。省略すると的は描かない。
                       的は、半面を縦横半分ずつ4つに分けた区画のうち、打つ人から見て左
                       (左利きは右)・エンドライン側の区画の真ん中。大きさは --target-r で変える。
    --target-x, --target-y   的の中心を数字(mm)で決める。両方そろえて指定する。
                       指定すると、上の自動の位置より優先する(12/5 追加。アームが届くまでの仮の位置などに使う)。
    --target-r 150     的の丸の半径(mm)。仮の値
    --hold             すぐには映さず、まず的だけの画面(--hand がなければ真っ黒)を映して待つ。
                       スペースキーでヒートマップを映す。
                       1セット目のあと、感覚だけで振り返る間にヒートマップを見せないため。

キー操作: Esc または q で終了(--hold で待っている間は、スペースで映す)
          --compare のときは、c で前のセットの線を重ねる/消す(最初は今のセットだけ)
"""

import argparse
import csv
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from table_config import get_table

TABLE_W, TABLE_L = (int(v) for v in get_table()[:2])   # mm(X: 幅方向、Y: 長さ方向)
HUE_BGR = np.array([0, 140, 255], np.float32)      # オレンジ(1つの色相)
TOP_BGR = np.array([150, 225, 255], np.float32)    # いちばん多い所は少し明るく(同じ系統の色)
CUTOFF = 0.05     # 最大の5%未満は真っ黒にする(うっすら全体が光るのを防ぐ)
WINDOW = "heatmap"

# 前のセットの線(等高線)。最大を1としたときの高さ。外側ほど細い線
PREV_BGR = (255, 140, 0)                  # 青
PREV_LEVELS = [(0.25, 3), (0.5, 5), (0.75, 7)]   # (高さ, 線の太さmm)

# 的の丸
TARGET_BGR = (220, 220, 220)              # 白に近い灰色(セット中に台を明るくしすぎないよう、線だけ)
TARGET_THICK = 8                          # 線の太さ(mm)
TARGET_R = 150.0                          # 半径(mm)。仮の値
# 利き手 → 的を置く側。打つ人から見て向こう側(マシン側)の、右利きは左・左利きは右。
# 台の座標の原点(X=0)はマシン側から見て左の角なので、打つ人から見た左は X の大きい側になる。
# --test-pattern で原点の赤丸の位置を確かめ、逆だったらここを入れ替える。
HAND_SIDE = {"right": "far_x", "left": "zero_x"}


def target_center(hand, w, l):
    """的の丸の中心(台の座標 mm)。
    半面を縦横半分ずつ4つに分けた区画のうち、エンドライン側(Y の小さい側)で、
    打つ人から見て左(右利き)/右(左利き)の区画の真ん中。
    角に寄せすぎると、外側にずれた球が台の外に出て記録されず、そちら向きのずれが
    少なく見えるため、どの向きにも余白が残るこの位置にした(12/5 本人が決めた)。
    w, l は台の幅と長さ(table_config.py)。half(1525×1370)なら右利きで (1143.75, 342.5)"""
    y = l / 4
    if HAND_SIDE[hand] == "far_x":
        return w * 3 / 4, y
    return w / 4, y


def draw_target(img, hand, r=TARGET_R, center=None):
    """台の座標の画像(1画素=1mm、高さ=台の長さ、幅=台の幅)に、的の丸を線で描く。
    center=(x, y) を渡すと、その位置に描く(渡さなければ target_center で決める)"""
    l, w = img.shape[:2]
    cx, cy = center if center is not None else target_center(hand, w, l)
    cv2.circle(img, (int(round(cx)), int(round(cy))), int(round(r)), TARGET_BGR, TARGET_THICK)
    return img


def draw_prev_contours(img, xs, ys, bandwidth):
    """前のセットの密度を、塗らずに等高線(青い線)だけで重ねる。
    塗りどうしを重ねると色が混ざってどちらの球か分かりにくいので、前のセットは線にする"""
    if len(xs) == 0:
        return img
    d = density_map(xs, ys, bandwidth)
    for level, thick in PREV_LEVELS:
        mask = (d >= level).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img, contours, -1, PREV_BGR, thick)
    return img


def load_points(path):
    xs, ys = [], []
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            xs.append(float(row["x_mm"]))
            ys.append(float(row["y_mm"]))
    return np.array(xs), np.array(ys)


def density_map(xs, ys, bandwidth):
    """卓球台座標 1画素=1mm の密度画像(0〜1)を作る(ガウスカーネルの重ね合わせ)"""
    gx = np.arange(TABLE_W, dtype=np.float32)
    gy = np.arange(TABLE_L, dtype=np.float32)
    d = np.zeros((TABLE_L, TABLE_W), np.float32)
    for x, y in zip(xs, ys):
        kx = np.exp(-0.5 * ((gx - x) / bandwidth) ** 2)
        ky = np.exp(-0.5 * ((gy - y) / bandwidth) ** 2)
        d += np.outer(ky, kx)
    if d.max() > 0:
        d /= d.max()
    return d


def render_table_image(xs, ys, bandwidth, points, outline):
    """卓球台座標(1画素=1mm)の、黒背景のヒートマップ画像(BGR)"""
    img = np.zeros((TABLE_L, TABLE_W, 3), np.uint8)
    if len(xs) > 0:
        d = density_map(xs, ys, bandwidth)
        d[d < CUTOFF] = 0
        t = d[..., None]
        # 0→黒、中くらい→オレンジ、最大→明るいオレンジ(明るさで多さを表す)
        low = HUE_BGR * np.clip(t / 0.7, 0, 1)
        high = HUE_BGR + (TOP_BGR - HUE_BGR) * np.clip((t - 0.7) / 0.3, 0, 1)
        col = np.where(t <= 0.7, low, high)
        img = np.clip(col, 0, 255).astype(np.uint8)
    if outline:
        cv2.rectangle(img, (0, 0), (TABLE_W - 1, TABLE_L - 1), (90, 90, 90), 3)
        cv2.line(img, (TABLE_W // 2, 0), (TABLE_W // 2, TABLE_L - 1), (90, 90, 90), 2)
    if points:
        for x, y in zip(xs, ys):
            cv2.circle(img, (int(round(x)), int(round(y))), 8, (255, 255, 255), 2)
    return img


def render_test_pattern():
    """位置確認用: 10cmごとの格子(50cmごとに太く)、計測範囲の枠、センターライン、原点角の赤丸。
    数字は、ゆがめると逆さ・鏡文字になるので、ここでは描かずに位置(mm)だけ返す。"""
    img = np.zeros((TABLE_L, TABLE_W, 3), np.uint8)
    labels = []
    for x in range(0, TABLE_W + 1, 100):
        major = x % 500 == 0
        xx = min(x, TABLE_W - 1)
        cv2.line(img, (xx, 0), (xx, TABLE_L - 1), (255, 255, 255) if major else (150, 150, 150), 4 if major else 2)
        if x > 0:
            labels.append((f"{x // 10}", x, 0))
    for y in range(0, TABLE_L + 1, 100):
        major = y % 500 == 0
        yy = min(y, TABLE_L - 1)
        cv2.line(img, (0, yy), (TABLE_W - 1, yy), (255, 255, 255) if major else (150, 150, 150), 4 if major else 2)
        if y > 0:
            labels.append((f"{y // 10}", 0, y))
    cv2.rectangle(img, (0, 0), (TABLE_W - 1, TABLE_L - 1), (0, 255, 0), 8)
    cv2.line(img, (TABLE_W // 2, 0), (TABLE_W // 2, TABLE_L - 1), (0, 255, 0), 4)
    cv2.circle(img, (0, 0), 40, (0, 0, 255), -1)
    return img, labels


def draw_labels(proj_img, labels, H):
    """目盛りの数字を、ゆがめた後の画面にまっすぐ描く(台の座標 → 画面の位置だけ変換する)"""
    h, w = proj_img.shape[:2]
    for text, x, y in labels:
        p = cv2.perspectiveTransform(np.array([[[x, y]]], np.float32), H)[0, 0]
        px, py = int(p[0]), int(p[1])
        if 0 <= px < w and 0 <= py < h:
            cv2.putText(proj_img, text, (px + 6, py - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", nargs="?", default=None, help="着地点CSV(x_mm, y_mm の列)")
    parser.add_argument("--transform", default=None, help="projector_align.py で作った projector_transform.npz")
    parser.add_argument("--bandwidth", type=float, default=60.0)
    parser.add_argument("--points", action="store_true")
    parser.add_argument("--outline", action="store_true")
    parser.add_argument("--save", default=None)
    parser.add_argument("--no-show", action="store_true")
    parser.add_argument("--test-pattern", action="store_true")
    parser.add_argument("--table", default=None, help="台の名前(src/table_config.py)")
    parser.add_argument("--compare", default=None, help="前のセットの着地点CSV。青い線で重ねる")
    parser.add_argument("--hand", choices=["right", "left"], default=None, help="的の丸を描く(利き手)")
    parser.add_argument("--target-r", type=float, default=TARGET_R, help="的の丸の半径(mm)")
    parser.add_argument("--target-x", type=float, default=None, help="的の中心 X(mm)。--target-y と一緒に")
    parser.add_argument("--target-y", type=float, default=None, help="的の中心 Y(mm)。--target-x と一緒に")
    parser.add_argument("--hold", action="store_true", help="的だけの画面で待ち、スペースで映す")
    args = parser.parse_args()
    if (args.target_x is None) != (args.target_y is None):
        parser.error("--target-x と --target-y は両方そろえて指定してください")
    center = (args.target_x, args.target_y) if args.target_x is not None else None

    global TABLE_W, TABLE_L
    TABLE_W, TABLE_L = (int(v) for v in get_table(args.table)[:2])
    if args.transform is None and not (args.no_show and args.save):
        parser.error("--transform を指定してください(省略できるのは --save と --no-show を付けたときだけ)")

    if not args.test_pattern:
        if args.csv is None:
            parser.error("着地点CSVを指定してください(位置確認だけなら --test-pattern)")
        xs, ys = load_points(args.csv)
        print(f"着地点: {len(xs)}点")
        inside = (xs >= 0) & (xs <= TABLE_W) & (ys >= 0) & (ys <= TABLE_L)
        if (~inside).any():
            print(f"  (計測範囲の外の点 {int((~inside).sum())}個は映りません)")

    labels = None
    compare_img = None   # 前のセットの線を重ねた画像(--compare のときだけ)
    if args.test_pattern:
        table_img, labels = render_test_pattern()
        print("位置確認用の目盛りを映します(数字は原点角からのcm。赤丸が原点角)")
    else:
        table_img = render_table_image(xs, ys, args.bandwidth, args.points, args.outline)
        if args.compare:
            # 12/9: 前のセットの線は別の画像に描き、c キーで切り替える(最初は今のセットだけ)
            pxs, pys = load_points(args.compare)
            print(f"前のセット: {len(pxs)}点({args.compare})。c キーで青い線を重ねる/消す")
            compare_img = draw_prev_contours(table_img.copy(), pxs, pys, args.bandwidth)
        if args.hand:
            draw_target(table_img, args.hand, args.target_r, center)
            if compare_img is not None:
                draw_target(compare_img, args.hand, args.target_r, center)
    if args.transform is None:
        # プロジェクターの位置合わせがまだないとき: 台の座標のままの画像だけを保存する
        base, ext = os.path.splitext(args.save)
        os.makedirs(os.path.dirname(os.path.abspath(args.save)), exist_ok=True)
        cv2.imwrite(base + "_table" + ext, table_img)
        print(f"保存しました: {base}_table{ext}(台の座標のままの画像)")
        if compare_img is not None:
            cv2.imwrite(base + "_compare_table" + ext, compare_img)
            print(f"前のセットを重ねた画像: {base}_compare_table{ext}")
        return

    tf = np.load(args.transform)
    H = tf["H"]
    w, h = (int(v) for v in tf["size"])
    sx, sy = (int(v) for v in tf["screen_pos"])
    proj_img = cv2.warpPerspective(table_img, H, (w, h), flags=cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    if labels:
        draw_labels(proj_img, labels, H)
    proj_cmp = None
    if compare_img is not None:
        proj_cmp = cv2.warpPerspective(compare_img, H, (w, h), flags=cv2.INTER_LINEAR,
                                       borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))

    if args.save:
        os.makedirs(os.path.dirname(os.path.abspath(args.save)), exist_ok=True)
        cv2.imwrite(args.save, proj_img)
        base, ext = os.path.splitext(args.save)
        cv2.imwrite(base + "_table" + ext, table_img)
        print(f"保存しました: {args.save}(台の座標のままの画像: {base}_table{ext})")
        if proj_cmp is not None:
            cv2.imwrite(base + "_compare" + ext, proj_cmp)
            cv2.imwrite(base + "_compare_table" + ext, compare_img)
            print(f"前のセットを重ねた画像: {base}_compare{ext}")

    if not args.no_show:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.moveWindow(WINDOW, sx, sy)
        cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        if args.hold:
            # 的だけ(--hand がなければ真っ黒)を映して待つ。キーはこのウィンドウが選ばれているときだけ効く
            wait_img = np.zeros((TABLE_L, TABLE_W, 3), np.uint8)
            if args.hand:
                draw_target(wait_img, args.hand, args.target_r, center)
            wait_img = cv2.warpPerspective(wait_img, H, (w, h), flags=cv2.INTER_LINEAR,
                                           borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
            cv2.imshow(WINDOW, wait_img)
            print("ヒートマップの準備ができました。振り返りが終わったら、スペースで映します"
                  "(効かないときは投影の画面を一度クリック)")
            while True:
                k = cv2.waitKey(50) & 0xFF
                if k == ord(" "):
                    break
                if k in (27, ord("q")):
                    cv2.destroyAllWindows()
                    print("映さずに終わりました")
                    return
        cv2.imshow(WINDOW, proj_img)
        showing_cmp = False
        if proj_cmp is not None:
            print("投影中: 今のセットだけ(c で前のセットの線を重ねる/消す。Esc または q で終了)")
        else:
            print("投影中(Esc または q で終了)")
        while True:
            k = cv2.waitKey(50) & 0xFF
            if k in (27, ord("q")):
                break
            if k == ord("c") and proj_cmp is not None:
                showing_cmp = not showing_cmp
                cv2.imshow(WINDOW, proj_cmp if showing_cmp else proj_img)
                print("前のセットの線: " + ("重ねた" if showing_cmp else "消した"))
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()