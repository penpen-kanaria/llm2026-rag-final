# LLM講座2 2026 最終課題（Wikipedia RAG）提出コード

最終スコア 0.66279（run044）の、提出に使った検索・推論のコードと、使ったモデルの学習コードです。

- ノートブックはすべて出力を消した状態です。コンペの質問（questions.json）とその内容は、このリポジトリに含みません。
- データの処理と学習は、すべて Google Colab 上で実行しました（「ローカル ランタイムに接続」を含む）。
- 方法の詳しい説明は [docs/開発ドキュメント.md](docs/開発ドキュメント.md) にあります。

## 1. 提出に使った検索・推論コード

[inference/run044.ipynb](inference/run044.ipynb)：運営配布の rag_baseline.ipynb をもとに、次の所だけを変えたものです（冒頭のメモにも記載）。

- **[step1.1 config]**：RUN_ID、追加学習したリランカー（`ruri_ft`）、質問の分解の設定
- **[step4.2 reranker]・[step5.1 pipeline]**：リランカーのアンサンブル、2 記事目の検索、質問の分解（検索部分）
- **[step5.2 subq]**（追加したセル）：サブ質問モデルによる型の判定と、型ごとの資料の集め方
- **[step6.1 retrieval]**：検索設定の記録に項目を追加
- **[step7.1 generation-config]**：回答モデル（`GENERATOR` の model・revision）、プロンプト、生成の設定（温度 0 など）
- **[CFG check]**（追加したセル）：設定値と、使うモデルが公開されていることの確認だけを行う

編集不要のセル（step7.2・step8.1）は変えていません。

## 2. 学習済みモデル（Hugging Face、Public）

| 用途 | URL | 提出に使った revision |
|---|---|---|
| 回答生成 | https://huggingface.co/momo0729/qwen3.5-0.8b-raft | `d848b460178976b64646c3b2bd1d0c77e48d3a74`（SFT＋GRPO） |
| サブ質問（型・q1・q2） | https://huggingface.co/momo0729/qwen3.5-0.8b-subq | `28f53d10a78734c778df856e9f326105e7eb4308` |
| 途中の答え（サブ質問への回答） | https://huggingface.co/momo0729/qwen3.5-0.8b-sqa | `3f04cfa7845709b0e1cdce2ebf2f5f6ebf540e23` |
| リランカー | https://huggingface.co/momo0729/ruri-v3-reranker-310m-qhop | `e54205d41df6799f08b6f7845800146d0b7ee9b6` |

回答モデルの系統は、次のとおりです。

1. Qwen/Qwen3.5-0.8B
2. run028（`80b0397a7edc6f72c7af59d5ea200c444d5c1a51`）
3. SFT（`105a39b23c1fee73693b5610b738a40b6f6c7e66`）
4. GRPO（`d848b460…`、提出に使用）

いずれも同じリポジトリの revision です。

## 3. 学習コード（実行した順）

ノートブックの既定値は、開発中に試した別の設定になっている所があります。下の「設定」の列が、提出に使ったモデルを作ったときの値です。

| 順 | ファイル | 作るもの | 設定 |
|---|---|---|---|
| 1 | training/syn_more.ipynb、training/cells/syn_count.py・syn_fix.py | auto-wiki-qa の 2 問を規則でつないだ 2 段の問題（syn_awq.jsonl・syn_awq2.jsonl） | — |
| 2 | training/cells/jem_loose.py | JEMHopQA の根拠のチャンクの照合（ゆるめた段階 A〜D） | — |
| 3 | training/raft_data2.ipynb | 回答モデル 1 段目の学習データ（R5：JEMHopQA・JSQuAD を連鎖検索にかけた資料） | `R5_INCLUDE_SUB4=True`, `R5_REQUIRE_EVIDENCE=False` |
| 4 | training/raft_train2.ipynb | 回答モデル 1 段目（run028） | `SINGLE_SRC="jsq_m"`, `USE_DORA=True`, `JEM_MIX_K=2`, `QUALITY_FILTER=True`, LR 5e-5, 2 エポック, W=0.5 |
| 5 | training/raft_data3.ipynb | R6：合成の 2 段の問題と JEMHopQA を、質問の分解の検索にかけた並びと根拠（r6_data.jsonl） | `R6_EXTRA_SYN` で syn_awq2 を追加 |
| 6 | training/raft_data4.ipynb | R7：TyDi QA（日本語・Primary Task）を検索にかけた資料 | — |
| 7 | training/rr_train.ipynb | リランカー（ruri-v3-reranker-310m の追加学習） | `TRAIN_TARGET="ruri"`, `RR_DATA="r6"`, `RR_INCLUDE_DEV=True`, `RR_EXCLUDE_FROM=WORK+"/syn/syn_awq2.jsonl"`, LR 2e-5, 1 エポック |
| 8 | training/subq_train.ipynb | サブ質問モデル | `SUBQ_INCLUDE_DEV=True`, LR 3e-5, 1 エポック, W=1 |
| 9 | training/sqa_train.ipynb | 途中の答えのモデル | LR 3e-5, 1 エポック, W=1 |
| 10 | training/dec_eval.ipynb の [HH data] | 回答モデル 2 段目の学習データ（JEMHopQA の dev 200 問・R6 の dev 以外・jem_loose の段階 A・B を、提出と同じ検索にかけた 4 件の資料） | `HH_RURI="dev"`（7 のリランカー） |
| 11 | training/raft_train5.ipynb（T1〜T6） | 回答モデル 2 段目（SFT） | `DEV_SPLIT="all"`, LR 2e-5, 1 エポック, `ANS_TOKEN_W=1.0`, `N_CTX=4`, W=0.3（`UPLOAD_DIR=MERGED_DIR+"_w30"`） |
| 12 | training/raft_train5.ipynb（G1〜G3、T6） | 回答モデルの GRPO（提出に使用） | `GRPO_START_DIR=MERGED_DIR+"_w30"`, G=8, 8 問/回, 60 回, LR 1e-5, β=0.02, `UPLOAD_DIR=GRPO_OUT` |

- training/cells/ は、ノートブックとは別のセルとして Colab で実行したコードです（同じセッションのノートブックに貼って実行）。
- 学習データの中身を人が見て採否を決めることはしていません。条件はすべて機械的に判定できる形で、全件に一律に適用しました。

## 4. 使用したデータとライセンス

- JEMHopQA (https://github.com/aiishii/JEMHopQA) CC BY-SA 4.0
- JSQuAD / JGLUE (https://github.com/yahoojapan/JGLUE) CC BY-SA 4.0
- cl-nagoya/auto-wiki-qa (https://huggingface.co/datasets/cl-nagoya/auto-wiki-qa) CC BY-SA 4.0
- JaQuAD (https://github.com/SkelterLabsInc/JaQuAD) CC BY-SA 3.0
- TyDi QA (https://huggingface.co/datasets/google-research-datasets/tydiqa) Apache-2.0
- 配布チャンク集合（日本語 Wikipedia 由来）CC BY-SA 4.0

ベースモデルは Qwen/Qwen3.5-0.8B（Apache-2.0）と cl-nagoya/ruri-v3-reranker-310m（Apache-2.0）です。どのデータをどのモデルに使ったかは、各モデルの README に記載しています。
