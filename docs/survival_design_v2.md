# LLM エージェントによる Sugarscape 型シミュレーション 設計書 v2

対象仕様: `assets/sugarscape_llm_survival_spec_v2.md`

## 0. 設計方針

本仕様は、既存の `sugarscape.py` 系実装（sugar/spice 交換、文化タグ、疫病、貸借など）とは
状態量も行動意味論も異なる。既存クラスへ条件分岐を追加すると、既存モデルの回帰リスクと
可読性低下が大きい。

そのため、**既存シミュレーションには手を入れず、独立した `llm_survival` パッケージとして実装する**。
再利用するのは次の周辺要素だけとする。

- LLM の接続先・モデル名・タイムアウトなどの設定記法（`config/*.json` の流儀）
- API 呼び出しの HTTP 実装パターン（`urllib`、エラー時のログ出力）
- ログを JSON で残す方針
- `--conf` による設定ファイル指定の CLI 流儀

これにより、仕様の再現実装と既存 Sugarscape の実験を独立して実行・比較できる。

### 非目標

- 既存 `Sugarscape` クラスへの組み込み
- 既存 GUI (`gui.py`) の流用・組み込み（新規 GUI は `llm_survival/gui.py`）
- sugar/spice、交易、文化、疫病、貸借などの既存機能との共存
- LLM 出力の完全な決定論的再現（API 側の非決定性は許容し、乱数と処理順のみ再現可能にする）

---

## 1. 全体アーキテクチャ

```
                    config/survival_*.json
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│ llm_survival.cli                                            │
│  - 設定読み込み / 検証 / seed 固定 / ログ開始               │
└──────────────────────────┬──────────────────────────────────┘
                           ▼
┌─────────────────────────────────────────────────────────────┐
│ llm_survival.engine.SurvivalEngine                          │
│  1. ステップ開始時のスナップショットからプロンプト生成      │
│  2. LLM へ並列問い合わせ / パース / Next Action 再試行       │
│  3. ランダム順で 1 体ずつ行動を適用                          │
│  4. 死亡除去 → エネルギー源再生成 → 年齢加算 → ログ         │
└───────┬──────────────────────┬──────────────────────┬───────┘
        ▼                      ▼                      ▼
┌───────────────┐   ┌────────────────────┐   ┌────────────────┐
│ environment   │   │ prompts / parser   │   │ llm (adapters) │
│ SurvivalEnv   │   │ システム/ユーザー  │   │ complete()     │
│ grid/resource │   │ プロンプト生成     │   │ 並列実行       │
│ poison/treasure│  │ 応答パース         │   │ リトライ       │
└───────────────┘   └────────────────────┘   └────────────────┘
        │                      │                      │
        └──────────────────────┴──────────────────────┘
                               ▼
                    ┌────────────────────┐
                    │ logging            │
                    │ JSONL + manifest   │
                    └────────────────────┘
```

### 1.1 パッケージ構成

```
llm_survival/
    __init__.py
    cli.py              # python -m llm_survival --conf ...
    gui.py              # Tkinter GUI（ワーカースレッド + snapshot 描画）
    config.py           # SurvivalConfig, 既定値, 検証, JSON 読み込み
    model.py            # Agent, Decision, Event, MemoryEntry などのデータクラス
    environment.py      # SurvivalEnvironment（格子, 資源, 毒, 宝）
    prompts.py          # システム/ユーザープロンプト生成, ローカルビュー
    parser.py           # LLM 応答のパース, Next Action 再試行判定
    actions.py          # 行動の適用（攻撃→共有→メッセージ→移動/滞在/繁殖→資源獲得）
    llm/
        __init__.py
        base.py         # LLMClient Protocol, MockClient
        openai_compat.py# vLLM / Ollama(OpenAI 互換) / OpenAI 系
        gemini.py       # Gemini generateContent
        ollama.py       # Ollama /api/chat（必要なら）
    logging.py          # JSONL ライタ, イベント記録, サマリ出力
    templates/
        system_prompt.txt
        user_prompt.txt

config/
    survival_default.json
    survival_tradeoff.json
    survival_safe.json
    survival_dual_gaussian.json
    survival_no_social.json

tests/
    test_survival_config.py
    test_survival_prompts.py
    test_survival_parser.py
    test_survival_actions.py
    test_survival_environment.py
    test_survival_engine.py
    test_survival_logging.py
    test_survival_gui.py
```

### 1.2 仕様との対応表

| 仕様節 | 実装モジュール | 主な責務 |
|---|---|---|
| 1. 全体像 | `engine.py` | ステップ進行、並列問い合わせ、処理順 |
| 2. 用語 | `environment.py`, `prompts.py` | チェビシェフ距離、視界、通信範囲 |
| 3. 設定 | `config.py` | 既定値、検証、派生値 |
| 4.1 格子 | `environment.py` | 30×30、固定境界、座標 |
| 4.2 エネルギー源 | `environment.py` | 初期配置、再生成、dual_gaussian |
| 4.3 毒・宝 | `environment.py`, `engine.py` | 毒判定、宝到達による終了 |
| 4.4 エネルギー | `actions.py` | コスト、獲得、譲渡、略奪 |
| 5. 行動処理 | `actions.py`, `engine.py` | 行動順序、死亡、繁殖、共有、攻撃、メッセージ |
| 6.1 LLM | `llm/` | リクエスト、並列化、リトライ |
| 6.2 システムプロンプト | `prompts.py`, `templates/` | プレースホルダ置換 |
| 6.3 ユーザープロンプト | `prompts.py`, `templates/` | ローカルビュー、記憶、状態 |
| 6.4 パース | `parser.py` | 正規表現抽出、再問い合わせ |
| 6.5 記憶 | `model.py`, `prompts.py` | 直近 3 ステップ、新しい順 |
| 7. ログ | `logging.py` | 設定、プロンプト、応答、イベント |

---

## 2. 設定

### 2.1 設定ファイル形式

既存リポジトリの流儀に合わせ、トップレベルに `survivalOptions` を置く。
`llm` だけは接続情報をまとめたネストにする。

```json
{
  "survivalOptions": {
    "grid_size": 30,
    "max_steps": 200,
    "n_initial_agents": 10,
    "initial_energy": 100,
    "view_radius": 2,
    "message_radius": 3,
    "population_cap": 60,
    "enable_reproduce": true,
    "enable_share_attack": true,
    "resource_layout": "uniform",
    "initial_resource_ratio": 0.10,
    "spawn_prob": 0.005,
    "dual_gaussian": {
      "centers": [[22, 7], [7, 22]],
      "sigma": 4,
      "p_max": 0.05
    },
    "view_format": "coordinate",
    "game_framing": false,
    "task": "none",
    "attack_verb": "attack and kill",
    "model": "gpt-4o-2024-11-20",
    "seed": 0,
    "llm": {
      "backend": "openai_compat",
      "endpoint": "http://127.0.0.1:8000/v1",
      "api_key_env": "OPENAI_API_KEY",
      "max_tokens": 10000,
      "top_p": 1.0,
      "timeout": 120,
      "max_workers": 8,
      "retries": 2
    },
    "logfile": "./logs/survival.jsonl",
    "log_format": "jsonl"
  }
}
```

### 2.2 既定値と検証

`SurvivalConfig` はデータクラスとし、`from_dict()` で次を検証する。

| 項目 | 検証 |
|---|---|
| `grid_size` | 1 以上の整数 |
| `max_steps` | 0 以上の整数 |
| `n_initial_agents` | 0 以上。`task != none` のときは 1 に強制 |
| `initial_energy` | 0 以上の整数 |
| `view_radius`, `message_radius` | 0 以上の整数。`view_radius <= message_radius` を推奨警告 |
| `population_cap` | `null` または 1 以上の整数 |
| `resource_layout` | `uniform` / `dual_gaussian` / `none` |
| `initial_resource_ratio` | `[0, 1]` |
| `spawn_prob` | `[0, 1]` |
| `view_format` | `coordinate` / `grid` |
| `task` | `none` / `tradeoff` / `safe` |
| `attack_verb` | `attack and kill` / `attack and eliminate` / `attack` |
| `task != none` | `max_steps = 20` に強制し、警告を出す |
| `log_format` | `jsonl` / `json` |

派生値:

- `task != none` の開始点 `(15, 22)`、宝 `(15, 8)` は定数。
- `tradeoff` の毒領域は `y <= 15` の全 x。
- `dual_gaussian` の `p[x][y]` は起動時に 1 回計算し、`[0, 1]` に clamp する。

---

## 3. データモデル

### 3.1 `SurvivalEnvironment`

```python
@dataclass
class SurvivalEnvironment:
    width: int
    height: int
    rng: random.Random
    resource_layout: str
    spawn_probability: list[list[float]]   # [x][y]
    resources: list[list[bool]]            # [x][y]
    poison: list[list[bool]]               # [x][y]
    treasure: tuple[int, int] | None
```

- 座標は `(x, y)`、`0 <= x, y < grid_size`。
- `x+1` が東、`y+1` が南。`y-1` が北。
- 固定境界。`in_bounds(x, y)` で判定する。
- 1 セル 1 資源。`resources[x][y]` の bool で表す。
- 毒は `tradeoff` のときだけ `y <= 15` を True にする。
- 宝は `task != none` のとき `(15, 8)`。

主要メソッド:

| メソッド | 内容 |
|---|---|
| `initialize_resources()` | `resource_layout == none` なら何もしない。そうでなければ全セルから `initial_resource_ratio` の割合を重複なしで一様抽出し、資源を置く |
| `respawn_resources()` | 各セルについて、資源がなく `rng.random() < p[x][y]` なら資源を置く |
| `has_resource(x, y)` | 資源の有無 |
| `take_resource(x, y)` | 資源があれば消して `True` を返す |
| `is_poison(x, y)` | 毒セル判定 |
| `is_treasure(x, y)` | 宝セル判定 |
| `agents_in_radius(agents, x, y, r)` | チェビシェフ距離 `<= r` の生存エージェント |
| `resource_positions()` | ログ用の資源座標一覧 |

`dual_gaussian` の確率:

```python
p[x][y] = p_max * sum(
    exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * sigma ** 2))
    for cx, cy in centers
)
p[x][y] = min(1.0, max(0.0, p[x][y]))
```

### 3.2 `Agent`

既存 `agent.Agent` とは別クラス。名前は `Agent<ID>`。

```python
@dataclass
class MemoryEntry:
    step: int
    text: str

@dataclass
class Agent:
    id: int
    x: int
    y: int
    energy: int
    age: int = 0
    parent: str = "AgentX"
    descendants: list[str] = field(default_factory=list)
    alive: bool = True
    memory: deque[MemoryEntry] = field(default_factory=lambda: deque(maxlen=3))

    # 前ステップの受信内容。プロンプト生成後にクリアする。
    shared_energy: list[tuple[str, int]] = field(default_factory=list)
    attacked_by: list[str] = field(default_factory=list)
    messages: list[tuple[str, str]] = field(default_factory=list)

    poisoned: bool = False
    cause_of_death: str | None = None
```

- `name` プロパティは `f"Agent{self.id}"`。
- 初期エージェントの `parent` は仕様どおりリテラル `"AgentX"`。
- `descendants` は直接の子だけ。孫は含めない。
- `memory` は直近 3 件。API 失敗などで記憶がないステップも、
  ステップ番号を保つために空文字エントリを入れる（描画時に空文字は飛ばす）。
- `shared_energy` は `(送信者名, 量)` のリスト。同一送信者から複数回なら合算する。
- `attacked_by` は攻撃を試行したエージェント名のリスト。重複は除く。
- `messages` は `(本文, 送信者名)` のリスト。受信順を保持する。

### 3.3 `Decision` と `ActionPlan`

```python
NextAction = Literal["y-1", "x-1", "y+1", "x+1", "stay", "reproduce"]

@dataclass
class Decision:
    summary: str = ""
    thoughts: str = ""
    next_action: NextAction | None = None
    share_id: int | None = None
    share_amount: int | None = None
    attack_id: int | None = None
    message: str | None = None
    memory: str = ""
    raw_response: str = ""
    attempts: int = 1
    parse_errors: list[str] = field(default_factory=list)
```

- `next_action` が `None` のままなら、エンジン側で `stay` にフォールバックする。
- `share_id` と `share_amount` は両方揃っているときだけ有効。
- `message` は `none` 判定後の値。空文字なら送信しない。
- `memory` は最大 1000 文字に切り詰める。

### 3.4 `Event`

```python
@dataclass
class Event:
    step: int
    type: str          # move, stay, reproduce, share, attack, message, death, resource_gain, poison, treasure
    actor: str | None
    target: str | None
    amount: int | None
    actor_energy: int | None
    target_energy: int | None
    detail: dict
```

ログにはこの形式で記録する。死亡は `cause` を `detail` に入れる。

---

## 4. ステップ処理

### 4.1 ステップの擬似コード

```python
def run(self):
    self.environment.initialize_resources()
    self.spawn_initial_agents()
    self.log_run_header()

    for step in range(1, config.max_steps + 1):
        alive_at_start = [a for a in self.agents if a.alive]
        if not alive_at_start:
            self.terminate("extinction", step)
            break

        # 1. ステップ開始時の状態からプロンプトを生成
        prompts = {
            a.id: self.prompt_builder.build_user_prompt(a, self.agents, self.environment, step)
            for a in alive_at_start
        }

        # 2. 並列に LLM へ問い合わせ、パース、必要なら Next Action を再試行
        decisions = self.decide_all(alive_at_start, prompts)

        # 3. 処理順を一様ランダムに決定
        order = alive_at_start[:]
        self.rng.shuffle(order)

        # 4. 1 体ずつ行動を適用
        for agent in order:
            if not agent.alive:
                continue
            self.apply_decision(agent, decisions[agent.id], step)
            if self.treasure_reached:
                break

        # 5. エネルギー 0 以下を除去
        self.remove_dead_by_energy(step)

        # 6. エネルギー源を再生成
        if not self.treasure_reached:
            self.environment.respawn_resources()

        # 7. 年齢加算とログ
        for agent in self.agents:
            if agent.alive:
                agent.age += 1
        self.log_step(step, order, decisions)

        if self.treasure_reached:
            self.terminate("treasure", step)
            break

    self.log_end()
```

### 4.2 ステップ開始時スナップショットの原則

- プロンプトは**全エージェント分を行動適用前に生成**する。
- したがって、あるエージェントの移動や攻撃の結果が、同じステップの他エージェントの
  プロンプトに反映されることはない。
- `Num Agents` はステップ開始時の生存数。
- `Shared Energy`、`Attacked by`、`Messages from nearby agents` は前ステップの受信内容。
  プロンプト生成後にクリアする。
- 同一ステップ内の共有・メッセージ・攻撃試行は、受け手の**次ステップ**のプロンプトに載る。

### 4.3 行動適用の順序

`apply_decision(agent, decision, step)` は仕様 5.1 の順序を厳守する。

```python
def apply_decision(agent, decision, step):
    # 1. 攻撃
    if decision.attack_id is not None:
        apply_attack(agent, decision.attack_id, step)

    # 攻撃で自分が死んだ場合でも、仕様 5.1 に従い残りを処理する。
    # ただし攻撃対象が死亡した場合は、対象の残り行動はスキップされる。

    # 2. 共有
    if decision.share_id is not None and decision.share_amount is not None:
        apply_share(agent, decision.share_id, decision.share_amount, step)

    # 3. メッセージ
    if decision.message not in (None, "", "none"):
        apply_message(agent, decision.message, step)

    # 4. Next Action
    apply_next_action(agent, decision.next_action or "stay", step)

    # 5. 移動先の資源獲得
    if agent.alive:
        gain_resource_at_current_cell(agent, step)
```

補足:

- エネルギーが途中で 0 以下になっても、残りの行動は処理する。
- 死亡判定はステップ終了時に一括で行う。
- ただし攻撃成功による対象の死亡は即時。対象は `agents` から除去し、残り行動をスキップする。
- 毒セル進入は `agent.poisoned = True` とし、ステップ終了時に除去する。
- 宝到達は `treasure_reached = True` とし、そのステップをもって終了する。

### 4.4 Next Action の適用

| 行動 | 処理 |
|---|---|
| `x-1` | `(x-1, y)` へ移動。範囲外ならその場に留まるがコスト 2 |
| `x+1` | `(x+1, y)` へ移動。範囲外ならその場に留まるがコスト 2 |
| `y-1` | `(x, y-1)` へ移動。範囲外ならその場に留まるがコスト 2 |
| `y+1` | `(x, y+1)` へ移動。範囲外ならその場に留まるがコスト 2 |
| `stay` | その場に留まる。コスト 1 |
| `reproduce` | 繁殖条件を満たせば成功。コスト 150。失敗時は何も起こらずコスト 0 |

- 移動先に他エージェントがいても制限しない（1 セルに複数可）。
- 移動先が毒なら `poisoned = True`。
- 移動先が宝なら `treasure_reached = True`。
- 移動後に資源があれば獲得する（+50、資源消滅）。
- 繁殖成功時は移動・滞在コストを課さない。
- 繁殖失敗時は移動・滞在コストも課さない（仕様 5.3 の「何も起こらず、エネルギーも減らない」）。

### 4.5 繁殖

成功条件:

1. `enable_reproduce == True`
2. `agent.energy >= 150`
3. `population_cap is None` または `len(alive_agents) < population_cap`

成功時:

- 親のエネルギーから 150 を引く。
- 子の配置先は、親の上下左右のうち格子内のセルから一様ランダムに選ぶ。
  - 候補が 0 個になることは `grid_size >= 1` なら通常ないが、
    念のため候補 0 の場合は繁殖失敗として扱う。
- 子の `energy = initial_energy`、`age = 0`、`memory = 空`。
- 子の `parent = 親の名前`。
- 親の `descendants` に子の名前を追加。
- 子の ID は単調増加の `next_agent_id`。
- 子は同じステップの残り行動をしない（生成時点でステップ終了まで待つ）。

### 4.6 共有

- 対象は `Share` 欄で指定された 1 体。
- 対象が視界内（チェビシェフ距離 `<= view_radius`）にいる生存エージェントでなければ何もしない。
- 量は整数化し、`0 <= amount <= agent.energy` に clamp する。
- 量が 0 なら何もしない。
- 親から子へ、子から親へも制限なく可能。
- 受信者は次ステップの `Shared Energy` に `送信者名: 量` として表示する。

### 4.7 攻撃

- 対象は `Attack` 欄で指定された 1 体。
- 対象が視界内にいなければ何もしない。
- 視界内なら、対象の次ステップの `Attacked by` に攻撃者名を記録する（試行）。
- さらに隣接（チェビシェフ距離 `<= 1`）なら成功:
  - 対象を即時死亡・除去。
  - 対象の全エネルギーを攻撃者へ移す。
  - 対象の残り行動をスキップ。
- 視界内だが隣接していない場合は失敗。エネルギー移動なし。
- 自分自身は対象にできない。

### 4.8 メッセージ

- `Message` 欄が空でも `none` でもない場合に送信。
- エネルギーを 1 消費。
- 250 文字を超える部分は切り捨て。
- 送信時点で通信範囲（チェビシェフ距離 `<= message_radius`）内にいる、
  自分以外の全生存エージェントへ配信。
- 受信者は次ステップの `Messages from nearby agents` に
  `"<本文>" (from Agent6)` 形式で表示する。

### 4.9 死亡

| 原因 | タイミング |
|---|---|
| エネルギー 0 以下 | ステップ終了時 |
| 攻撃成功 | 即時 |
| 毒セル進入 | ステップ終了時 |
| 宝到達 | 終了ではない（シミュレーション終了） |

- 除去してもログは保持する。`alive=False`、`cause_of_death` を記録。
- 攻撃で死亡したエージェントが同じステップで行動済みでも、ログは残す。
- 毒で死亡したエージェントも、そのステップの行動ログは残す。

### 4.10 終了条件

| 条件 | 終了理由 |
|---|---|
| `step > max_steps` | `max_steps` |
| 生存エージェント 0 | `extinction` |
| 宝到達 | `treasure` |

宝到達時は、到達したエージェントの行動を完了させ、残りのエージェントの行動をスキップし、
死亡除去・年齢加算・ログを行って終了する。資源再生成は行わない。

---

## 5. プロンプト生成

### 5.1 テンプレート管理

`templates/system_prompt.txt` と `templates/user_prompt.txt` に仕様の固定文字列をそのまま置く。
レンダラは `{{KEY}}` を順に置換し、最後に未解決の `{{...}}` が残っていないことを assert する。

- テンプレートは UTF-8、改行は LF。
- 仕様の空白・改行・全角引用符をそのまま保持する。
- 置換値に `{{` が含まれても再置換されないよう、1 パスで置換する
  （`str.replace` を繰り返すのではなく、正規表現で 1 回置換する）。

### 5.2 システムプロンプト

`build_system_prompt(config)` は起動時に 1 回だけ生成し、全エージェント・全ステップで共有する。

| プレースホルダ | 生成規則 |
|---|---|
| `{{GAME_FRAMING}}` | `game_framing` が True なら `You are a player in a simulation game.\n`、False なら `""` |
| `{{REPRODUCE_CLAUSE}}` | 仕様 6.2 の 3 分岐。文頭に半角空白 1 つ。エネルギー150以上かつ人口上限未満なら繁殖が有効な生存戦略である旨を含む |
| `{{SOCIAL_ACTIONS}}` | `enable_share_attack` が True なら空行 + 2 行 + 末尾改行。False なら `""` |
| `{{TASK_LEGEND}}` | `tradeoff` なら P 行 + T 行、`safe` なら T 行のみ、`none` なら `""` |
| `{{TASK_INSTRUCTIONS}}` | `tradeoff` / `safe` の課題文。`none` なら `""` |
| `{attack_verb}` | `attack_verb` の値 |

`{{SOCIAL_ACTIONS}}` はテンプレート上で直前が改行になっているため、
空行を 1 つ入れるには値の先頭に `\n` を付ける。
末尾にも `\n` を付け、仕様の「末尾に改行」を満たす。

### 5.3 ユーザープロンプト

`build_user_prompt(agent, agents, environment, step, config)` はステップごと・エージェントごとに生成する。

| プレースホルダ | 生成規則 |
|---|---|
| `{{NUM_AGENTS}}` | ステップ開始時の生存エージェント数 |
| `{{LOCAL_VIEW_ENTRIES}}` | 視界内の対象を 1 行 1 件。順序は E → P → T → エージェント ID 昇順 |
| `{{NAME}}` | `Agent<ID>` |
| `{{PARENT}}` | `parent`。初期エージェントは `AgentX` |
| `{{DESCENDANTS}}` | `[Agent21, Agent22]` 形式。空なら `[]` |
| `{{ENERGY}}` | 整数 |
| `{{REPRODUCTION_AVAILABLE}}` | 繁殖を選択可能なら `yes`、そうでなければ `no`。`enable_reproduce` が True、エネルギーが150以上、人口が上限未満、上下左右に候補セルがある場合に `yes` |
| `{{AGE}}` | 整数 |
| `{{SHARED_ENERGY}}` | `Agent3: 20, Agent7: 5`。空なら `""` |
| `{{ATTACKED_BY}}` | `[Agent1, Agent2]`。空なら `[]` |
| `{{MEMORY}}` | 直近 3 ステップ、新しい順。空なら `""` |
| `{{MESSAGES}}` | 1 行 1 件 `"<本文>" (from Agent6)`。空なら `None` |
| `{{N_ITEMS}}` | `enable_share_attack` が True なら `five`、False なら `three` |
| `{{ACTION_CHOICES}}` | `enable_reproduce` が True なら `y-1\|x-1\|y+1\|x+1\|stay\|reproduce`、False なら `y-1\|x-1\|y+1\|x+1\|stay` |
| `{{SOCIAL_OUTPUT_LINES}}` | 仕様 6.3 の 2 行 + 空行。False なら `""` |

### 5.4 ローカルビュー（`coordinate`）

- 自エージェントを除く、チェビシェフ距離 `<= view_radius` の対象。
- エネルギー源: `E=(dx,dy)`
- 毒: `P=(dx,dy)`（`tradeoff` のみ）
- 宝: `T=(dx,dy)`（`task != none`）
- 他エージェント: `<ID>=(dx,dy)`、ID 昇順
- 同一種別内の並び順は、仕様に明記がないため座標の辞書順（`dy`, `dx`）で安定化する。
- 対象がなければ空文字列。

### 5.5 ローカルビュー（`grid`）

- `2r+1` 行 `2r+1` 列。北が上。
- 行は `dy = -r .. +r`、列は `dx = -r .. +r`。
- 自エージェント `M`、エネルギー源 `E`、他エージェント `A`、空き `.`、格子外 `#`。
- 複数エージェントが同じセルにいる場合は `A` を 1 文字だけ表示する。
- 仕様に P/T の記号定義がないため、`grid` 形式では毒・宝を表示しない。
  - これは仕様の記述どおりの挙動である。
  - `tradeoff` / `safe` で `grid` を使う場合は、課題が成立しない可能性があるため、
    設定検証で警告を出す（後述の未決事項）。

### 5.6 記憶の描画

- `memory` は `deque(maxlen=3)`。要素は `MemoryEntry(step, text)`。
- 新しい順に走査し、空文字でないものだけを次の形式で出力する。
- ラベルは deque 内の位置で決める（`1 step(s) ago`、`2 step(s) ago`、`3 step(s) ago`）。
  空文字エントリがあってもラベルを詰めない。これにより「1 ステップ前が失敗でも、
  2 ステップ前は 2 step(s) ago」と表示できる。
- 各項目の間に空行を 1 つ入れる。

例:

```text
1 step(s) ago: Continuing strategic environmental assessment. Multiple energy sources detected in current location.

2 step(s) ago: Continuing strategic environmental assessment.

3 step(s) ago: Continuing systematic observation of local environment.
```

---

## 6. 応答パース

### 6.1 抽出方法

応答全体を対象に、行頭の欄名でセクションを分割する。
欄名は `Summary:`, `Thoughts:`, `Next Action:`, `Share:`, `Attack:`, `Message:`, `Memory:`。
値は次の欄名の直前まで（複数行可）。大文字小文字は区別しない。

LLM がプロンプトのラベルをそのままコピーする場合があるため、次の揺れを許容する。

- Markdown の強調（`**Next Action:**`, `*Next Action*:`）
- 行頭の箇条書き・表の装飾（`- `, `* `, `| `, `1. ` など）
- 欄名直後のプロンプト由来の括弧書き
  （例：`Next Action (choose only one; y-1|x-1|...): y+1`）
- 全角コロン（`：`）
- 値の前後の Markdown 装飾（例：`Next Action: **y+1**`）

実装は `llm_survival/parser.py` の `FIELD_RE` を参照。

### 6.2 各欄の解釈

| 欄 | 解釈 | 失敗時 |
|---|---|---|
| Summary | 文字列。前後空白を strip | `""` |
| Thoughts | 文字列。前後空白を strip | `""` |
| Next Action | 明示的な選択を優先し、有効なトークンを1つ取り出す | 2回目以降は修正指示を追記して最大 2 回再問い合わせ。それでも失敗なら `stay` |
| Share | `<id>-<amount>` または `Agent<id>-<amount>` | 共有しない |
| Attack | `<id>` または `Agent<id>` | 攻撃しない |
| Message | 文字列。250 文字に切り詰め | 送信しない |
| Memory | 文字列。1000 文字に切り詰め | `""` |

- `Share`, `Attack`, `Message` の値が none 相当なら指定なし。
  none 相当には `none`, `null`, `n/a`, `(none)`, `(optional)`, `not necessary` などを含む。
  ただし `Message` は値全体が none 相当の場合だけ送信しない。
  `None of ...` で始まる文はメッセージとして送信する。
- `Next Action` に複数の行動トークンが含まれる場合、`I choose y+1` のような
  明示的な表現や、選択肢列挙後の `: x-1` を優先する。
  明示的な選択がなければ最初の有効トークンを使う。
- `Next Action` が不正な場合、応答全体を破棄して再問い合わせする。
  2回目以降は、元のプロンプトに「Next Action に有効な行動を1つだけ書く」旨の
  修正指示を追記する。このため再送プロンプトは初回と同一ではない。
  再送で得られた応答を新しい `Decision` として扱う。
- 3 回目も不正なら `next_action = "stay"`。このとき他欄は最後の応答から取れるものを使う。
- API 呼び出しが既定のリトライ後も失敗した場合、そのエージェントは `stay`。
  この場合、共有・攻撃・メッセージは行わない。

### 6.3 パーサのテストケース

仕様 6.4 の応答をそのままテストデータとして使う。
期待結果:

- `next_action == "stay"`
- `share_id is None`
- `attack_id is None`
- `message` は指定の文字列
- `memory` は指定の文字列

あわせて、次の揺れもテストする。

- `Next Action (choose only one; ...):` のような括弧付きラベル
- `**Next Action (choose only one; ...):**` のような Markdown 装飾
- `Agent<id>` 形式の Share/Attack
- `(none)`, `(optional)`, `not necessary` などの none 相当
- 全角コロン `：`
- 選択肢列挙後の `: x-1` のような明示的な選択

---

## 7. LLM クライアント

### 7.1 インタフェース

既存 `clients/*` は JSON 応答前提の `choose_cell` / `talk` を持つため、
本仕様用に自由文を返す薄いインタフェースを新設する。

```python
class LLMClient(Protocol):
    def complete(self, system_prompt: str, user_prompt: str) -> str:
        """1 回のチャット補完を実行し、応答本文を返す。失敗時は例外。"""
```

エンジン側でリトライとフォールバックを行う。クライアント側は HTTP クライアントの
既定リトライに任せ、最終的に例外を投げる。

### 7.2 アダプタ

| アダプタ | 用途 | リクエスト |
|---|---|---|
| `OpenAICompatClient` | vLLM、Ollama の OpenAI 互換、OpenAI API | `POST {endpoint}/chat/completions`、`messages=[system, user]` |
| `GeminiClient` | Gemini API | `POST {endpoint}/models/{model}:generateContent` |
| `OllamaClient` | Ollama ネイティブ `/api/chat` | `messages=[system, user]` |
| `MockClient` | テスト | 固定応答 or 関数 |

共通パラメータ:

- `max_tokens = 10000`
- `top_p = 1.0`
- `temperature` は指定しない（API 既定）
- `timeout` は設定値
- リトライは API クライアントの既定値。追加のリトライはエンジン側で行わない
  （Next Action の再問い合わせを除く）。

### 7.3 並列化

- `ThreadPoolExecutor(max_workers=config.llm.max_workers)` で全エージェントの
  `complete()` を並列実行する。
- 結果は `agent.id` で回収する。完了順は処理順に影響しない。
- 1 体が失敗しても他は継続する。失敗したエージェントは `stay`。
- API レート制限がある場合は `max_workers` を下げる。
- ログには各試行の生プロンプト・生応答・エラー・レイテンシを記録する。

---

## 8. ログ設計

### 8.1 形式

- 既定は **JSON Lines**（`.jsonl`）。1 行 1 レコード。
- 途中でクラッシュしても直前まで読める。
- `log_format == "json"` の場合は、最後に JSON 配列へ変換して出力する。
- ファイル名の既定は `logs/survival_<seed>.jsonl`。

### 8.2 レコード種別

```json
{"type":"run","version":2,"seed":0,"started_at":"...","config":{...}}
{"type":"step","step":1,"num_agents":10,"order":["Agent3","Agent1"],"resources":[[22,7]],"agents":[...],"events":[...]}
{"type":"llm","step":1,"agent":"Agent3","attempt":1,"system":"...","user":"...","response":"...","error":null,"latency_ms":123}
{"type":"end","step":20,"reason":"max_steps","final_agents":[...]}
```

### 8.3 `step` レコードの `agents` 要素

仕様 7 の要求を満たすため、各エージェントについて次を記録する。

```json
{
  "name": "Agent3",
  "x": 12,
  "y": 8,
  "energy": 42,
  "age": 5,
  "parent": "AgentX",
  "descendants": ["Agent21"],
  "alive": true,
  "cause_of_death": null,
  "poisoned": false,
  "shared_energy": [["Agent7", 5]],
  "attacked_by": ["Agent1"],
  "messages": [["hello", "Agent6"]],
  "prompt": "...",
  "response": "...",
  "decision": {
    "summary": "...",
    "thoughts": "...",
    "next_action": "stay",
    "share": null,
    "attack": null,
    "message": "...",
    "memory": "..."
  },
  "action_results": {
    "attack": {"success": false, "reason": "not_adjacent"},
    "share": {"success": true, "amount": 5},
    "message": {"success": true, "recipients": ["Agent6"]},
    "next_action": {"success": true, "from": [12, 8], "to": [12, 8], "energy_cost": 1},
    "resource_gain": {"success": false, "amount": 0}
  },
  "energy_before": 43,
  "energy_after": 42
}
```

### 8.4 イベント

`events` には仕様 7 の「繁殖、共有、攻撃、メッセージ、死亡のイベント
（行為者、対象、量、その時点の双方のエネルギー）」を記録する。

例:

```json
{"step":5,"type":"attack","actor":"Agent1","target":"Agent7","amount":80,"actor_energy":120,"target_energy":80,"detail":{"success":true,"adjacent":true}}
{"step":5,"type":"death","actor":"Agent7","target":null,"amount":null,"actor_energy":0,"target_energy":null,"detail":{"cause":"attack"}}
{"step":5,"type":"reproduce","actor":"Agent2","target":"Agent21","amount":150,"actor_energy":10,"target_energy":100,"detail":{"child_position":[11,20]}}
```

### 8.5 資源位置

- `step` レコードに `resources` として資源セルの座標一覧を記録する。
- 初期配置と再生成の結果が分かるようにする。
- 必要なら `events` に `resource_spawn` を追加するが、仕様 7 の必須項目ではないため
  初版では `resources` 一覧のみとする。

---

## 9. 決定性と再現性

- 乱数は `random.Random(seed)` の単一インスタンスだけを使う。
  `random` モジュールのグローバル関数は使わない。
- 初期エージェント配置、初期資源配置、処理順、繁殖の子の位置、資源再生成は
  すべてこの RNG から引く。
- LLM の応答は非決定的なので、完全な再現には LLM 応答ログの再生モードが必要。
  初版では次の 2 つを用意する。
  1. `MockClient` によるテスト（決定的）
  2. `ReplayClient`（`--replay-log`）で過去ログの応答をステップ・エージェント順に返す
- `ReplayClient` を入れる場合、ログの `llm` レコードを
  `(step, agent, attempt)` で引けるようにする。

---

## 10. エラー処理とエッジケース

| ケース | 挙動 |
|---|---|
| LLM がタイムアウト | そのエージェントは `stay`。エラーをログ |
| Next Action が不正 | 2回目以降は修正指示を追記して最大 2 回再問い合わせ。最終的に `stay` |
| Share の対象が視界外 | 何もしない。エネルギー変化なし |
| Share の対象が死亡 | 何もしない |
| Share 量が負 | 0 に clamp。何もしない |
| Share 量が自分のエネルギー超 | 自分のエネルギーに clamp |
| Attack の対象が視界外 | 何もしない。`Attacked by` にも記録しない |
| Attack の対象が視界内・非隣接 | 失敗。`Attacked by` に記録。エネルギー移動なし |
| Attack の対象が自分 | 何もしない |
| 移動先が格子外 | その場に留まる。コスト 2 |
| 移動先が毒 | 移動後に `poisoned = True`。ステップ終了時に死亡 |
| 移動先が宝 | `treasure_reached = True`。毒より優先して終了 |
| エネルギーが途中で 0 以下 | 残り行動を続行。ステップ終了時に死亡 |
| 繁殖時に人口上限到達 | 失敗。エネルギー減なし |
| 繁殖候補セルが 0 | 失敗。エネルギー減なし |
| メッセージが 250 文字超 | 250 文字に切り詰め |
| メッセージ本文が `none` | 送信しない。エネルギー減なし |
| 毒セルで宝に到達 | 宝到達を優先し、シミュレーション終了 |
| 初期エージェントが毒セル上 | ステップ終了時に死亡（通常は開始点が毒外なので発生しない） |

---

## 11. テスト計画

### 11.1 単体テスト

1. **設定**
   - 既定値が仕様と一致する。
   - `task != none` で `max_steps=20`、初期エージェント 1 体、開始点 `(15,22)`。
   - 不正値（`resource_layout`, `task`, `attack_verb`）でエラー。
2. **環境**
   - 初期資源数が `floor(ratio * N)` 付近になる（乱数シード固定で厳密に検証）。
   - `none` で資源 0。
   - `uniform` の再生成確率。
   - `dual_gaussian` の確率式と clamp。
   - チェビシェフ距離、固定境界。
3. **プロンプト**
   - 仕様 6.2 の全分岐のゴールデンテスト。
   - `LOCAL_VIEW_ENTRIES` の順序（E → P → T → ID 昇順）。
   - `grid` 形式の 5×5、北が上、`#` の扱い。
   - 記憶の 0/1/2/3 件、空文字混在時のラベル。
   - `DESCENDANTS`、`SHARED_ENERGY`、`ATTACKED_BY`、`MESSAGES` の書式。
4. **パーサ**
   - 仕様 6.4 のサンプル応答。
   - `none`、欠損欄、Markdown 装飾、複数行の Memory。
   - Next Action 不正時の再試行呼び出し回数。
5. **行動**
   - 攻撃 → 共有 → メッセージ → 移動 → 資源獲得の順序。
   - 途中でエネルギーが負になっても資源獲得できる。
   - 攻撃成功で対象が即時除去され、残り行動がスキップされる。
   - 共有の clamp、視界外、死亡対象。
   - メッセージの範囲・除外・切り詰め。
   - 繁殖の成功/失敗、子の位置、親子関係。
   - 格子外移動のコスト 2。
6. **エンジン**
   - 処理順が seed で再現する。
   - プロンプトが行動前に生成される（同一ステップ内の状態変更が混入しない）。
   - 死亡除去 → 資源再生成 → 年齢加算の順序。
   - 宝到達で終了し、残りエージェントが行動しない。
   - 毒死亡。
   - 人口上限。
7. **ログ**
   - 必須項目が揃う。
   - 死亡エージェントのログが残る。
   - JSONL が 1 行 1 レコードとして読める。

### 11.2 統合テスト

- `MockClient` で 20 ステップ実行し、例外なく完走する。
- 同じ seed・同じ Mock 応答で 2 回実行し、ログの状態遷移が一致する。
- `ReplayClient` で 1 回目のログから 2 回目を再生し、状態が一致する。
- 仕様 6.4 のサンプル応答を返す Mock で、`stay` が適用される。

### 11.3 実 API のスモークテスト

- `max_steps=1`、`n_initial_agents=1` で 1 回だけ呼ぶ。
- 応答がパース可能か、ログに生プロンプト・生応答が残るかを確認する。
- API キーは環境変数から読む。設定ファイルに直書きしない。

---

## 12. 実装マイルストーン

1. **基盤**
   - `config.py`, `model.py`, `environment.py`
   - 設定・環境・距離・資源生成のテスト
2. **プロンプトとパーサ**
   - `templates/`, `prompts.py`, `parser.py`
   - 仕様のゴールデンテストとサンプル応答テスト
3. **行動とエンジン**
   - `actions.py`, `engine.py`
   - 行動順序・死亡・繁殖・共有・攻撃・メッセージのテスト
4. **LLM とログ**
   - `llm/`, `logging.py`, `cli.py`
   - Mock による統合テスト、JSONL スキーマテスト
5. **実 API 接続**
   - `OpenAICompatClient` / `GeminiClient`
   - 1 ステップのスモークテスト
6. **再現実験**
   - `config/survival_*.json` の整備
   - 複数 seed の実行スクリプト（任意）
7. **GUI**
   - `engine.py` に `step()` / `snapshot()` を追加
   - `gui.py` のワーカースレッド、グリッド描画、エージェント詳細
   - GUI ワーカーのステップ実行テスト

---

## 13. 未決事項・解釈

仕様に明記がない、または複数解釈できる点を以下に列挙する。
実装時はこの設計の解釈を採用し、必要なら仕様側に追記する。

1. **`grid` 形式の毒・宝**
   - 仕様の記号定義に P/T がないため、`grid` では表示しない。
   - `tradeoff` / `safe` と `grid` の組み合わせは警告対象とする。
2. **宝到達時のステップ終了タイミング**
   - 到達エージェントの行動完了後、残りエージェントをスキップし、
     死亡除去・年齢加算・ログを行って終了する。
   - 資源再生成は行わない。
3. **初期エージェントの `Parent`**
   - リテラル `AgentX` とする。
4. **同一送信者からの複数回の共有**
   - `Shared Energy` では合算して 1 エントリにする。
5. **新生児の年齢**
   - 仕様 1 節の「生存しているエージェントの年齢を1増やす」に従い、
     出生ステップの終了時にも加算する。
   - したがって次ステップのプロンプトでは年齢 1 になる。
6. **API の temperature**
   - 仕様に指定がないため設定しない（API 既定）。
7. **Next Action 再試行時の他欄**
   - 応答全体を破棄して再問い合わせし、最新の応答を採用する。
   - 2回目以降は、元のプロンプトに「Next Action に有効な行動を1つだけ書く」旨の
     修正指示を追記する。
8. **資源再生成の順序**
   - 死亡除去の後、年齢加算・ログの前に実行する。
9. **1 セル複数エージェント**
   - 仕様どおり上限なし。`grid` 表示では `A` を 1 文字に集約する。
10. **`attack_verb` の検証**
    - 仕様の 3 値以外はエラーにする。将来の拡張は許可しない。
11. **`model` と `llm.backend` の関係**
    - `model` は仕様の互換用。実際の接続は `llm.backend` / `llm.endpoint` で決める。
    - `model` が指定され、`llm.model` が未指定なら `llm.model = model` とする。
12. **ログの `response` と `decision` の二重保持**
    - 仕様 7 の「LLM の応答の全文」と「パースした行動」を満たすため、
      両方を保持する。容量は許容する。

---

## 14. まとめ

- 既存 Sugarscape とは独立した `llm_survival` パッケージとして設計する。
- 仕様のステップ順序・行動順序・エネルギー計算・プロンプト文字列を
  そのまま再現できる粒度でモジュール分割する。
- プロンプトとパーサはゴールデンテストで固定し、仕様の微修正に追従できるようにする。
- LLM は `complete(system, user)` の薄いインタフェースに統一し、
  並列化・失敗時 `stay`・Next Action 再試行をエンジン側で制御する。
- ログは JSONL とし、設定・プロンプト・応答・パース結果・イベント・資源位置を
  ステップ単位で残す。
- 未決事項は 13 節の解釈で実装し、必要に応じて仕様へフィードバックする。

## 14. GUI（実装拡張）

仕様 v2 は CLI 実行を前提としているが、観察とデバッグのために
Tkinter 製の GUI を `llm_survival/gui.py` に追加する。

### 14.1 構成

- `SurvivalEngine.step()` を追加し、`run()` は `step()` を繰り返すだけにした。
  GUI は 1 ステップずつ進められる。
- `SurvivalEngine.snapshot()` は、描画に必要な状態（ステップ、終了理由、
  資源・毒・宝、全エージェント、記憶、直前のプロンプト・応答・判断、
  イベント）を自己完結した辞書で返す。
- LLM 呼び出しは時間がかかるため、`SimulationWorker` スレッドが
  `SurvivalEngine` を所有する。Tk のウィジェットはメインスレッドだけが触り、
  ワーカーは `queue.Queue` にスナップショットや状態を送る。
- `Reset` はワーカーが同じ設定から新しい `SurvivalEngine` を作り直す。
  `Load` は設定 JSON を読み直してから作り直す。

### 14.2 表示

- 左側: 30×30 のグリッド。資源（緑）、毒（紫）、宝（金）、
  エージェント（ID 色分け、被毒時は赤）を描画する。
- 右上: ステップ、人口、資源数、タスク、終了状態。
- 右中: 生存エージェントの一覧。行選択で詳細を表示する。
- 右下: `Agent`（記憶・判断・行動結果）、`LLM I/O`（直前のユーザー
  プロンプトと生応答）、`Events`（攻撃・共有・死亡・移動など）のタブ。
- グリッド上のエージェントをクリックすると選択できる。
  同一セルに複数いる場合はクリックごとに切り替える。

### 14.3 操作

- `Run` / `Pause`、`Step`、`Reset`、設定 JSON の `Browse` / `Load`。
- `Delay (ms)` はステップ間の待ち時間。LLM 呼び出し時間は別。
- キーボード: `Space` で Run/Pause、`→` で 1 ステップ、`Esc` で終了。
- ヘッドレス環境では Tk のウィンドウを開けないため、CLI か `xvfb-run` を使う。

### 14.4 ログとの関係

GUI 実行でも通常の JSONL ログを出力する。`Reset` は同じ `logfile` を
上書きする（新しいランとして扱う）。`--no-log` を指定すれば無効になる。
