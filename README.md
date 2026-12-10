# XMCD Image Alignment

2枚の測定データを読み込み、基準画像Aに対して画像Bを平行移動させるデスクトップアプリです。整数ピクセルの位置合わせ候補を自動で探し、候補ごとに0.1ピクセル刻みで再探索できます。比較画面で採用する候補を決めたら、XMCD差分画像と数値データを保存できます。

## インストールと起動

Python、Tkinter、および以下のライブラリが必要です。Windowsでは、スクリプトを置いたフォルダでPowerShellを開いて実行します。
私はVsCodeを使用しています。

```powershell
py -m pip install numpy scipy matplotlib pillow
py "xmcd_app(1).py"
```

ファイル名が `xmcd_app.py` の場合は、起動コマンドのファイル名も変更してください。macOS・Linuxでは `py` を `python3` に読み替えます。Tkinterが使えるかは `py -m tkinter` で確認できます。候補探索を高速化したい場合は、任意で `py -m pip install opencv-python` を実行してください。

## 入力データ

- 画像Aと画像Bの**測定テキストを1ファイルずつ**用意します。1行目は列名、2行目以降は空白またはタブで区切った数値です。
- 列名で `X`、`Y` と信号列を指定します。既定の信号は `ch2/ch0` です。測定ファイルの列名に合わせて **Numerator**（分子）と **Denominator**（分母）を変更できます。
- AとBで同じX・Y座標の格子を使い、各座標の組を1回ずつ記録してください。座標がそろっていない場合や、信号比が有限な画素が70%未満の場合は読み込み時にエラーが表示されます。

```text
X   Y   ch0   ch2
0   0   100   98
1   0   102   99
0   1   101   97
1   1   100   96
```

上記は列構成の例です。位置合わせには、模様を比較できる測定範囲を含むデータを使ってください。

## 位置合わせから保存まで

1. **Reference A** にhelicity +、**Moving B** にheliicity -を指定し（XMCDの定義に従ってください）、**Load / Reset** を押します。
2. **Search integer-pixel candidates** を押します。探索範囲は画像サイズから自動で決まり、画面下部に表示されます。
3. ギャラリーで候補を選び、**Refine SELECTED (0.1 px)** で再探索します。残っている候補を一括で再探索する場合は **Auto-refine ALL remaining (0.1 px)** を使います。2候補を同じ色範囲で比べるには、それぞれの **Compare** にチェックを入れ、**Compare 2 XMCD maps** を押します。
4. 必要なら **Fine adjustment (pixels)** で `dx` と `dy` を調整します。正の `dx` はBを右へ、正の `dy` はBを上へ移動します。**XMCD subtraction order** で差分の符号を選びます。既定は `A - B` で、`B - A` に切り替えられます。
5. 再探索後の候補を選び、**CONFIRM FINAL 0.1 px ALIGNMENT** を押します。**FINAL XMCD - save** タブで色範囲やカラーバーを調整し、**SAVE FINAL XMCD (PNG + TXT)** で保存します。

## 保存されるファイル

| ファイル | 内容 |
| --- | --- |
| `result.png` | 最終XMCD差分画像。色範囲、カラーバー、軸ラベルなどを調整できます。 |
| `result.txt` | `X`、`Y`、Aの信号比、位置合わせ後のBの信号比、和、XMCD差分の6列です。ヘッダーに入力ファイル名、移動量、差分の順序などを記録します。 |
| `result_image_only.png` | **Also save image ONLY** を選んでいる場合に出力される、枠・軸・カラーバーなしの画像です。 |

最終出力は、位置合わせ後にAとBの有効画素が重なる領域を囲む矩形に切り出します。矩形内の欠損はTXTで `NaN`、PNGで白になります。PNGのカラースケール中央も白なので、欠損の判別にはTXTを使ってください。

途中の比較結果を残す場合は **Export aligned TXT + PNG**、最終TXTを開き直して色範囲などを調整する場合は **OPEN SAVED FINAL TXT** を使います。

## 2次元FFT

位置合わせを確定するか、保存済みの最終TXTを開いた後、**2D FOURIER TRANSFORM (FFT) of final XMCD** を押します。FFTには等間隔のX・Y格子が必要です。Hann窓の有無や振幅・パワーの表示を切り替えられます。**SAVE FFT PNG + TXT** でグラフと数値を保存できます。周波数軸は、測定座標の単位あたりの周期数です。

## うまくいかないとき

- **column … missing** と表示されたら、最初の行の列名と **Numerator / Denominator** の指定を確認してください。
- **X/Y grids differ** と表示されたら、2ファイルの座標と各軸の点数を確認してください。
- 確定ボタンが使えない場合は、0.1ピクセル刻みの再探索を完了し、結果を1件選択してください。
- 重ね合わせが不自然な場合は、**Overlay** または **High-pass overlay** で同じ特徴が重なるかを確認し、別候補や手動調整を試してください。位置合わせの対象はX・Y方向の平行移動です。
