# Publication 03 — 再現手順

[日本語版本文](README_JP.md) | [English article](README.md)

以下にコード・モデル・データ・掲載図の再現手順と再現性確認結果を示す。

## 1. 使用する環境

元の学習済みSACファイルには Python 3.9.10、Stable-Baselines3 2.7.1、PyTorch 2.6.0+cpu、NumPy 1.21.5、Gymnasium 1.1.1、Cloudpickle 2.0.0 と記録されている。原則として従来の実験環境をそのまま使用する。SciPy 1.7.1 は従来の環境記録に基づき、Matplotlibの厳密な版は未確認。必要な場合のみ `requirements.txt` を参照する。添付モデルは信頼済みのものに限ってロードする。

以下のコマンドはこのフォルダのルートから実行する。

## 2. 補助格子の診断（任意・確認済み）

```bash
python src/validate_neural_lyapunov.py --aux-check-only
```

Quadratic/Neural検証の補助格子（1440×220点）を、旧コードの等面積格子と、意図した原点近傍の対数間隔格子の2通りで評価する。既存の評価レベルと固定モデルを使用し、探索や面積算出は再実行しない。

出力は `results/aux_check/neural_reoptimization_validation/auxiliary_grid_comparison.csv`。この診断で確認するのは、厳密な正のマージン件数（`strict_margin_violations`）、許容値超過件数（`margin_violations`、許容値10^-8）、集合逸脱件数（`invariance_violations`）、最大マージン。許容値と厳密な減少条件の判定を混同しない。

旧版の補助格子指定 `polar(1440,220,.23)` は原点近傍の対数間隔格子ではなかった。修正版では `polar(1440,220,.23,origin=True)` とした。元の実験環境で実モデルを用いた診断を実施し、旧格子では厳密違反点0、原点近傍格子では各6,218、許容値超過および集合逸脱はいずれも0となることを確認した。最大マージンは約2.264×10^-14である。診断結果の原本は `results/reference/diagnostics/auxiliary_grid_comparison.csv` に保存している。

## 3. 掲載図の再生成

```bash
python src/plot_figures.py
```

`results/reference/` の保存済みCSVおよび固定ニューラルモデルを用い、`figures/` に3枚の図を生成する。RL方策の再学習、面積計算、違反点探索は行わない。

`--metrics-only` を付けるとマージン曲線のみ生成可能（NumPy・Matplotlibで実行可能）。

## 4. 軽量動作確認（必要に応じて）

```bash
python src/validate_neural_lyapunov.py --quick
python src/evaluate_safety_filter.py --quick
```

出力先は `results/quick/`。粗い格子の結果であり、本文の最終値と一致することを期待しない。

## 5. 本文の最終比較を再計算する場合

```bash
python src/validate_neural_lyapunov.py
python src/evaluate_safety_filter.py
```

出力先は `results/recomputed/`。参照CSVとは分離され、学習済みモデルも上書きしない。通常モードは高解像度かつ時間がかかる。主要な面積、評価レベル、違反点、数値許容値超過件数、集合逸脱件数、介入件数を参照CSVと照合する。参照CSVは元の実験環境で整理後の両スクリプトを通常モードで再実行して得た結果である。

再計算後の結果を図示する場合（両比較の再計算済みであること）：

```bash
python src/plot_figures.py --results-dir results/recomputed --out results/recomputed/figures
```

## 6. 設計・学習を再実行する場合（任意、最終比較には不要）

```bash
python src/quadratic_shape_search.py
python src/quadratic_shape_validation.py
python src/train_neural_lyapunov.py
```

前段の二次形式設計・検証とニューラル学習を再実行するコード。学習は複数seed・時間上限による選択を行うため、同じチェックポイントが必ず得られるとは限らない。元の最終結果は `models/neural_reoptimization_best.pt`（選択seed=1、step=5000）で再現する。新規学習モデルは `results/recomputed/neural_training/` に保存される。新しいモデルを評価する場合は検証2本に `--checkpoint <path>` を指定する。

## 7. コード整理で行った変更

- 以前の学習コードの一部を文字列として読み取り `exec` していた制御器のロードを、明示的な共通モジュール `src/system.py` に切り出した。システム、DARE、原点補正、float変換、決定論的SAC推論、次状態計算式を維持する設計。
- 過去の形状探索に必要だった純粋な計算関数と旧基準行列（設計参照のみ）を形状探索スクリプトに残した。旧基準行列の実験は本文の最終比較には含めない。
- メインの探索・評価格子、倍率候補、数値許容値、面積算出式は、補助格子の修正を除いて変更していない。
- モデルはそのままコピーし、最終検証CSVは整理後のコードで再実行した結果の原本を採用した。出力先を分離した。
- Fig. 3のタイトルを "Sampled stability-assessment regions by policy" に変更した。
- リポジトリ作業環境ではCPU用PyTorch/SB3を利用できなかったため、Fig. 2/3は保存済みニューラルの重みから等価なfloat64 NumPy評価式で描画した。検出違反点のV値4点は参照CSVと約1.14e-13以内で一致した。Fig. 4は参照CSVから通常の描画スクリプトで生成した。NumPy評価は描画のみに使用した。実モデルによる数値検証は元のPython環境で両方のスクリプトを通常モードで実行して確認済みである。通常のPyTorch版描画は任意に実行できる。

## 8. 再現性確認結果（2026-12-30）

- Quadratic/Neural：修正前の参照値との差は両関数の厳密マージン違反件数（0→6,218）と最大マージン（0→約2.264×10^-14）のみ。面積・最小検出違反レベル・評価レベル・検出点座標・数値許容値超過件数・集合逸脱件数を含むその他の全項目は一致した。
- LQR/RL/SF：再計算した3行の集計CSVと9,009行の倍率マージン曲線CSVは修正前のデータと全項目一致した。SF採用集合内の介入数は0、RL最小検出違反点での最大許容倍率は0.999、SF最小検出違反点には離散候補内で許容倍率なし。
- 連続領域の安定性・正不変性の証明ではなく、有限サンプルに基づく数値評価である。
