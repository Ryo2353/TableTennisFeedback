"""
画像上の点をクリックしてピクセル座標(u, v)を記録するツール。

既知位置(ボールを置いた7か所など)の画像から、triangulate.py に渡す
(u, v)座標を手作業で拾うために使う。台の4隅のクリック(compute_table_pose.py 用)にも使う。
ノートPC側で実行すること(このサンドボックス環境にはディスプレイがないため実行できない)。

使い方:
    python pick_points.py <画像パス> [出力先フォルダ] [--max-dim N]

出力先フォルダを省略した場合は、従来通り画像と同じフォルダに保存する。
撮影データ(画像)と結果(json/確認画像)を分けたい場合は、2番目の引数で
出力先フォルダを指定する(例: python pick_points.py data/captures/.../known_01.png results/20260918/precision_check)。

画面に収まりきらない場合は --max-dim で表示サイズ(長辺のピクセル数)を
小さく指定する(デフォルト1000)。例: python pick_points.py known_01.png --max-dim 700

操作方法:
    左クリック       : その位置に点を追加(クリック順に0,1,2...と番号が振られる)
    マウスホイール   : マウスのある所を中心に、拡大 / 縮小(12/5 追加)
    右ボタンでドラッグ: 拡大しているとき、見ている場所を動かす(12/5 追加)
    '0' キー         : 拡大をやめて、画像全体の表示に戻す(12/5 追加)
    'z' キー         : 直前の点を1つ取り消す
    's' キー         : 保存して終了
    'q' / ESC        : 保存せず終了

    拡大しても、保存する座標は元画像の座標(フル解像度)。拡大して押すと、
    1画素より細かい位置(小数)で記録される。拡大した表示は補間せず、
    画素をそのまま大きく見せるので、線のふちがどの画素かが分かる。

保存されるファイル(画像と同じフォルダに):
    <画像名>_points.json : [[u1,v1], [u2,v2], ...] のリスト(クリック順)
    <画像名>_picked.png  : 点と番号を描き込んだ確認用画像

重要: カメラA画像とカメラB画像で、同じ物理的な点を「同じ順番」でクリックすること。
例えば既知位置1→2→3...の順でボールを置いたなら、カメラA・カメラB両方の画像で
その順番通りにクリックする。順番がずれると、triangulate.py が別々の点を
対応づけてしまい、結果が完全に狂う。

ウィンドウが画面より大きい場合は自動的に縮小表示するが、保存される座標は
常に元画像の解像度(フル解像度)基準になる。
"""

import sys
import os
import json
import cv2
import numpy as np

DEFAULT_MAX_DISPLAY_DIM = 1000
WHEEL_STEP = 1.25    # ホイール1目盛りで何倍にするか
MAX_ZOOM = 32.0      # 元画像の1画素を、画面で最大何画素にするか


def main():
    args = sys.argv[1:]

    max_display_dim = DEFAULT_MAX_DISPLAY_DIM
    if "--max-dim" in args:
        i = args.index("--max-dim")
        max_display_dim = int(args[i + 1])
        args = args[:i] + args[i + 2:]

    if len(args) not in (1, 2):
        print(__doc__)
        sys.exit(1)

    img_path = args[0]
    out_folder = args[1] if len(args) == 2 else None
    img = cv2.imread(img_path)
    if img is None:
        print(f"[エラー] 画像を読み込めません: {img_path}")
        sys.exit(1)

    h, w = img.shape[:2]
    fit = 1.0
    if max(h, w) > max_display_dim:
        fit = max_display_dim / max(h, w)
    disp_w, disp_h = int(w * fit), int(h * fit)   # 窓の大きさ(変えない)

    points = []  # フル解像度基準の(u, v)を保持

    # 表示の状態: z = 元画像1画素あたりの画面の画素数、(ox, oy) = 窓の左上に来る元画像の座標
    view = {"z": fit, "ox": 0.0, "oy": 0.0, "drag": None}

    window_name = f"pick_points - {os.path.basename(img_path)} (左:追加 ホイール:拡大 右ドラッグ:移動 0:全体 z:取消 s:保存 q:終了)"

    def clamp_view():
        """見ている範囲が画像の外にはみ出さないようにする"""
        view["z"] = min(max(view["z"], fit), MAX_ZOOM)
        vw, vh = disp_w / view["z"], disp_h / view["z"]   # 見えている範囲(元画像の画素)
        view["ox"] = min(max(view["ox"], 0.0), max(0.0, w - vw))
        view["oy"] = min(max(view["oy"], 0.0), max(0.0, h - vh))

    def to_image(x, y):
        """窓の座標 -> 元画像の座標(画素の中心を整数の位置とする)"""
        z = view["z"]
        return view["ox"] + (x + 0.5) / z - 0.5, view["oy"] + (y + 0.5) / z - 0.5

    def to_window(u, v):
        z = view["z"]
        return int(round((u + 0.5 - view["ox"]) * z - 0.5)), int(round((v + 0.5 - view["oy"]) * z - 0.5))

    def redraw():
        z = view["z"]
        # 元画像から、見えている範囲を切り出して窓の大きさにする
        # 画素の中心どうしが合うように: 窓の x+0.5 = z * (元の u+0.5 - ox)
        M = [[z, 0, z * (0.5 - view["ox"]) - 0.5], [0, z, z * (0.5 - view["oy"]) - 0.5]]
        interp = cv2.INTER_NEAREST if z >= 1.0 else cv2.INTER_AREA
        if interp == cv2.INTER_AREA:
            # 縮小は INTER_AREA が使える resize で行う(全体表示のとき)
            small = cv2.resize(img, (int(round(w * z)), int(round(h * z))), interpolation=cv2.INTER_AREA)
            x0, y0 = int(round(view["ox"] * z)), int(round(view["oy"] * z))
            disp = small[y0:y0 + disp_h, x0:x0 + disp_w].copy()
            if disp.shape[0] != disp_h or disp.shape[1] != disp_w:
                disp = cv2.copyMakeBorder(disp, 0, disp_h - disp.shape[0], 0, disp_w - disp.shape[1],
                                          cv2.BORDER_CONSTANT, value=(0, 0, 0))
        else:
            disp = cv2.warpAffine(img, np.float32(M), (disp_w, disp_h), flags=interp,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        r = 3 if z >= 4 else 5
        for i, (u, v) in enumerate(points):
            du, dv = to_window(u, v)
            cv2.circle(disp, (du, dv), r, (0, 0, 255), -1)
            cv2.putText(disp, str(i), (du + 8, dv - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(disp, f"x{z / fit:.1f}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imshow(window_name, disp)

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            u, v = to_image(x, y)
            points.append((u, v))
            print(f"  点{len(points) - 1}: (u={u:.1f}, v={v:.1f})")
            redraw()
        elif event == cv2.EVENT_MOUSEWHEEL:
            # マウスのある所が動かないように拡大・縮小する
            u, v = to_image(x, y)
            # ホイールの向きは flags の符号で分かる(前に回すと正、手前に回すと負)
            step = WHEEL_STEP if flags > 0 else 1 / WHEEL_STEP
            view["z"] *= step
            clamp_view()
            z = view["z"]
            view["ox"] = u + 0.5 - (x + 0.5) / z
            view["oy"] = v + 0.5 - (y + 0.5) / z
            clamp_view()
            redraw()
        elif event == cv2.EVENT_RBUTTONDOWN:
            view["drag"] = (x, y, view["ox"], view["oy"])
        elif event == cv2.EVENT_MOUSEMOVE and view["drag"] is not None:
            sx, sy, sox, soy = view["drag"]
            view["ox"] = sox - (x - sx) / view["z"]
            view["oy"] = soy - (y - sy) / view["z"]
            clamp_view()
            redraw()
        elif event == cv2.EVENT_RBUTTONUP:
            view["drag"] = None

    # 前と同じく、画面に収まるように縮められる窓にする(マウスの座標は OpenCV が表示の大きさに直してくれる)
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, disp_w, disp_h)
    cv2.setMouseCallback(window_name, on_mouse)
    redraw()

    print(f"\n画像: {img_path}  (元解像度 {w}x{h}, 表示倍率 {fit:.3f})")
    print("左クリックで点を追加、ホイールで拡大・縮小、右ドラッグで移動、'0'で全体、"
          "'z'で取消、's'で保存、'q'/ESCで保存せず終了。\n")

    while True:
        key = cv2.waitKey(20) & 0xFF
        if key == ord('z'):
            if points:
                removed = points.pop()
                print(f"  取消: (u={removed[0]:.1f}, v={removed[1]:.1f})")
                redraw()
        elif key == ord('0'):
            view.update(z=fit, ox=0.0, oy=0.0)
            redraw()
        elif key == ord('s'):
            break
        elif key == ord('q') or key == 27:
            print("保存せずに終了します。")
            cv2.destroyAllWindows()
            sys.exit(0)

    cv2.destroyAllWindows()

    base = os.path.splitext(os.path.basename(img_path))[0]
    if out_folder:
        os.makedirs(out_folder, exist_ok=True)
        stem = os.path.join(out_folder, base)
    else:
        stem = os.path.splitext(img_path)[0]
    json_path = f"{stem}_points.json"
    png_path = f"{stem}_picked.png"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump([[u, v] for u, v in points], f, ensure_ascii=False, indent=2)

    # 確認用画像(フル解像度に点を描き込んで保存)
    confirm_img = img.copy()
    for i, (u, v) in enumerate(points):
        cv2.circle(confirm_img, (int(round(u)), int(round(v))), 8, (0, 0, 255), -1)
        cv2.putText(confirm_img, str(i), (int(round(u)) + 12, int(round(v)) - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
    cv2.imwrite(png_path, confirm_img)

    print(f"\n{len(points)}点を保存しました:")
    print(f"  座標: {json_path}")
    print(f"  確認用画像: {png_path}")


if __name__ == "__main__":
    main()