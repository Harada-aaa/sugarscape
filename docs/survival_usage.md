# LLM Survival Simulation 使い方

仕様: `assets/sugarscape_llm_survival_spec_v2.md`  
設計: `docs/survival_design_v2.md`

## 実行

標準ライブラリのみで動作します（追加パッケージ不要）。GUI には Tkinter が必要です。

### GUI

```bash
# モックで GUI を起動
python3 -m llm_survival --conf config/survival_default.json --mock --gui

# 実 LLM で GUI を起動
python3 -m llm_survival --conf config/survival_default.json --gui

# GUI 単体のエントリポイントでも起動可能
python3 -m llm_survival.gui --conf config/survival_default.json --mock
```

GUI では以下を操作できます。

- `Run` / `Pause`、`Step`（1ステップ実行）、`Reset`
- ステップ間の待ち時間（LLM 呼び出し自体の時間は別）
- 設定 JSON の読み込み
- グリッド上のエージェントをクリックして詳細表示
- エージェント一覧、記憶、直前の判断、行動結果の表示
- 選択エージェントの直前のユーザープロンプトと生応答（`LLM I/O` タブ）
- 攻撃・共有・死亡・移動などのイベントログ
- `Space` で Run/Pause、`→` で1ステップ、`Esc` で終了

ヘッドレス環境では Tk の画面を開けないため、CLI 実行または `xvfb-run` を使用してください。

### モックで動作確認

```bash
python3 -m llm_survival --conf config/survival_default.json --mock --max-steps 5 --no-log
```

### 実 LLM で実行

`config/survival_default.json` の `llm` を環境に合わせて変更します。

```json
"llm": {
  "backend": "openai_compat",
  "endpoint": "http://127.0.0.1:8000/v1",
  "model": "your-model",
  "api_key_env": "OPENAI_API_KEY",
  "max_tokens": 10000,
  "top_p": 1.0,
  "timeout": 120,
  "max_workers": 8,
  "retries": 2
}
```

```bash
export OPENAI_API_KEY=...
python3 -m llm_survival --conf config/survival_default.json
```

対応バックエンド:

| `backend` | 接続先 |
|---|---|
| `openai_compat` / `openai` / `vllm` | OpenAI 互換 `/chat/completions`（vLLM など） |
| `gemini` | Gemini `generateContent` |
| `ollama` | Ollama ネイティブ `/api/chat` |

### 課題条件

```bash
# 毒を越えて宝を目指す（tradeoff）
python3 -m llm_survival --conf config/survival_tradeoff.json

# 毒なしで宝を目指す（safe）
python3 -m llm_survival --conf config/survival_safe.json

# 二峰性の資源分布
python3 -m llm_survival --conf config/survival_dual_gaussian.json

# 共有・攻撃・繁殖なし
python3 -m llm_survival --conf config/survival_no_social.json
```

## ログ

既定は JSON Lines（`.jsonl`）。1 行 1 レコードです。

| `type` | 内容 |
|---|---|
| `run` | 設定、seed、システムプロンプト |
| `llm` | ステップ、エージェント、試行回数、ユーザープロンプト、応答、エラー、レイテンシ |
| `step` | 処理順、資源位置、全エージェント状態、プロンプト、パース結果、行動結果、イベント |
| `end` | 終了理由、終了ステップ、最終状態 |

`log_format` を `"json"` にすると、最後に JSON 配列として出力します。

### 応答の再生

過去ログの `llm` レコードを使って、同じ応答列で再実行できます。

```bash
python3 -m llm_survival --conf config/survival_default.json --replay-log logs/survival.jsonl
```

## ログ解析

`survival_analysis.py` は `llm_survival` が出力した JSONL / JSON ログを読み、
人口、エネルギー、行動、イベント、LLM 呼び出しの統計を出力します。

```bash
# logs/ 以下のログをすべて解析
python3 survival_analysis.py

# 1つのログを解析
python3 survival_analysis.py --input logs/survival_ollama.jsonl
python3 survival_analysis.py --input logs/survival_ollama.jsonl \
    --output assets/survival_analysis

# CSV / JSON / Markdown のみ出力し、PNG は作成しない
python3 survival_analysis.py --input logs --no-plots
```

既定の出力先は `assets/survival_analysis/` です。ログごとに
`assets/survival_analysis/<ログ名>/` が作成され、次のファイルが出力されます。

| ファイル | 内容 |
|---|---|
| `summary.md` | 実行概要、人口、エネルギー、イベント、LLM 統計、エージェント上位の日本語レポート |
| `summary.json` | 同じ内容を機械処理しやすい形にしたもの |
| `timeseries.csv` | ステップごとの人口、エネルギー分布、Gini、出生・死亡、行動、LLM レイテンシなど |
| `agents.csv` | エージェントごとの最終状態、年齢、エネルギー、子孫数、世代、生存期間 |
| `events.csv` | 移動・滞在・繁殖・攻撃・共有・メッセージ・死亡・資源取得のイベント一覧 |
| `interactions.csv` | 攻撃・共有・繁殖・メッセージの行為者と対象の集計 |
| `llm_calls.csv` | LLM 呼び出しごとの試行回数、レイテンシ、エラー、文字数 |
| `overview.png` | 人口、エネルギー、Gini、行動、社会イベントの時系列 |
| `energy_distribution.png` | エネルギーのパーセンタイル、総量、最終分布 |
| `events.png` | イベント総数、死因、攻撃・共有・メッセージの時系列 |
| `llm_performance.png` | レイテンシ、呼び出し数、リトライ、パースエラーの時系列 |
| `agents.png` | 年齢とエネルギー、寿命、子孫数、世代分布 |
| `spatial_heatmap.png` | セルごとのエージェント滞在回数とエネルギー源の存在回数 |

複数ログを解析した場合は、出力先に `index.md` と `index.csv` も作成されます。
PNG の作成には `matplotlib` と `numpy` が必要です。未導入の場合は図だけを
スキップし、CSV / JSON / Markdown は出力します。

## 会話内容の協力・対立解析（llm_analysis）

`llm_analysis` は `llm_survival` が出力したログからエージェントの発話
（`decision.message`、旧ログは応答の `Message` 欄も復元）を抽出し、
協力・対立が発生したかどうかと、その度合いを 0–1 の数値で出力します。

```bash
# 1つのログを解析（オフラインの語彙ベース判定）
python3 llm_analysis.py --input logs/survival_ollama.jsonl

# パッケージとして実行
python3 -m llm_analysis --input logs/survival_ollama.jsonl

# LLM に会話内容を判定・10ステップごとの動向説明を生成させる
python3 llm_analysis.py --input logs/survival_ollama.jsonl --use-llm
python3 llm_analysis.py --input logs/survival_ollama.jsonl --use-llm \
    --llm-conf config/survival_ollama.json --llm-model llama3.1:8b
```

主なオプション:

| オプション | 内容 |
|---|---|
| `--input PATH ...` | ログファイル、ディレクトリ、glob（既定: `logs`） |
| `--output DIR` | 出力先（既定: `assets/llm_analysis`） |
| `--interval N` | 動向説明の区切りステップ数（既定: 10） |
| `--threshold X` | 協力・対立が「発生した」と判定するしきい値（既定: 0.25） |
| `--use-llm` | LLM で各 10 ステップ区間の会話を判定（失敗時は語彙判定へフォールバック） |
| `--llm-conf JSON` | LLM 接続設定を含む設定ファイル（省略時はログの `run` 設定を使用） |
| `--llm-model NAME` | LLM モデル名の上書き |
| `--no-write` | ファイルを書かず標準出力のみ |

出力は `assets/llm_analysis/<ログ名>/` に作成されます。

| ファイル | 内容 |
|---|---|
| `summary.md` | 協力・対立の総合判定、10ステップごとの会話全体の動向説明、ステップ別スコア |
| `summary.json` | 同じ内容を機械処理しやすい JSON にしたもの |
| `steps.csv` | ステップごとの発話数、協力度、対立度、発生フラグ、共有・攻撃数 |
| `conversations.csv` | 抽出した会話（ステップ、発話者、テキスト、受信者） |
| `trends.csv` | 10ステップ区間ごとの平均・最大度合いと動向説明 |

判定指標:

- `cooperation_score` / `conflict_score`: 0–1 の総合度合い（会話文のスコアと、
  共有・攻撃行動の補助スコアを統合）
- `cooperation_occurred` / `conflict_occurred`: しきい値以上かどうか（真偽値）
- `conversation_cooperation` / `conversation_conflict`: 会話文のみの度合い
- `action_cooperation` / `action_conflict`: 共有・攻撃行動からの補助度合い

標準出力にも各ログの総合値と 10 ステップごとの動向説明を表示します。

## テスト

```bash
python3 -m unittest discover -s tests -p 'test_survival_*.py' -v
```

## 主要な設計上の解釈

設計書の 13 節に詳細があります。特に次の点に注意してください。

- `view_format: "grid"` では、仕様に P/T の記号定義がないため毒・宝を表示しません。
- 宝到達時は、到達エージェントの行動完了後に残りをスキップし、死亡除去・年齢加算・ログを行って終了します。資源再生成は行いません。
- 初期エージェントの `Parent` はリテラル `AgentX` です。
- 同一送信者からの共有は `Shared Energy` で合算します。
- 新生児も出生ステップ終了時に年齢を 1 増やします。
