# 初始状态 VQA 正式评分器

此包实现冻结题库的逐题判分、语义归一化接口和正式汇总。测评真值与可见资格来自私有 manifest，评分器不会从模型回答反推真值或修改资格。模型推理 runner 与此包分离。

此包的单元测试与全合同接线验收使用固定样例或模拟 HTTP/JSON，不调用付费 Judge、不使用密钥、不执行仿真或机器人。固定 Judge 的线上小样本校准由独立 `validation/live_judge` 脚本执行，实际状态以各次不可覆盖报告为准；模拟接口测试不能替代线上判分一致性验收。发布数据是否完整冻结，以 release 验证记录为准。

## 模块与接口

- `schema.py`：私有题目契约、坐标、引用和原回答字符证据的检查。
- `kernel.py`：确定性公式；复用已测的 pilot 核心，补充坐标、冻结顺序比较对和整套参考方案选择。
- `parsing.py`：保守解析英文整数、声明的同义词、JSON 列表、算式和带身份的三维坐标。
- `assertions.py`：仅检查候选原文；明确否定/无法回答正常计 0，阻止从否定、猜测、比较或示例中提取正答案。
- `judge.py`：固定接口的语义归一化、两阶段 C 提取/匹配、账户互斥、请求间隔和首个合法结果缓存。
- `scoring.py`：`grade_item(item, prediction, judge=None)`；返回逐题得分或明确的不可评分原因。
- `plan_controls.py`：保守识别已有正确循环的纯控制收束；不把收束说明另当一个错误物理操作。
- `aggregation.py`：`aggregate(manifest, graded_items)`；完整性门槛与等权汇总。
- `cli.py`：`grade_dataset(manifest, predictions, judge=None)` 与批量命令。

私有 manifest 顶层为 `{"items":[...]}`。题目包含 `instance_id, task_name, layout_id, question_id, dimension, aggregation_group, question_en, scoring_type, eligibility, reference`。公开任务指令可另放 `public_instruction_en`。预测为 JSON/JSONL：`{"instance_id":"...","status":"normal","answer_text":"..."}`；HTTP/提供商缺测使用 `status="infrastructure_missing"`。额外 usage、模型和请求审计元数据不影响判分。

## 固定规则

| 题型 | 得分 | 主要边界 |
|---|---|---|
| `scalar_exact` / `enum_exact` | 完全正确 1，否则 0 | 接受固定同义词；无数量正负一容差 |
| `object_fact_units` / `binding_units` / `structured_semantic_units` | `T / (N + F)` | 原有槽位的误答只计一次 0；错误额外断言计 F |
| `multiset_f1` | `2TP / (2TP+FP+FN)` | 物体实例保留重复；种类题可事先声明去重 |
| `sequence_pairs` | `member_F1 × (0.5+0.5×order)` | 冻结不可比较的顺序对；不因此免除成员漏答 |
| `equation_tokens` | 正确固定槽位 /（必要槽位+额外错误槽位） | 保留 ?，不自动补解；漏掉中间槽位不移动其余槽位 |
| `point3d_2cm` | 正确身份且欧氏误差≤0.02米的对象数 /（必答数+错误额外输出数） | 以身份匹配，禁止按坐标最近邻找真值；同时报告 1/2/5厘米、误差和输出覆盖 |
| `C_plan_partial` | `AS_F1 × (0.5+0.5×POA_effective)` | AS-F1、POA 和约束覆盖分别报告；只选一整套合法参考方案 |

C 的 AS-F1 为 `2M/(N+P)`。节点匹配不含顺序；POA 检查已匹配节点间全部传递的必要先后关系。必要关系存在而没有可比较匹配对时，POA_effective=0；参考无必要关系时为 1。循环、宏步骤可以展开到必要语义单位；不要求逐物体枚举脚本。合法可选动作先过滤，必要操作遗漏或错误操作保留在公式中。

与此前已正确匹配的明确 For every/each 循环范围相同、且逐字只说 Repeat for all/each… 的未匹配收束节点，可作为循环控制中性处理并记录审计。原提取/匹配 JSON 不变，规则只调整有效预测集合。必须保持同源 action/属性，不能丢失实质范围限制、绕过较近的新循环、增加目标/次数/条件或物理操作；明确再次抓取、放置、按压等仍计入预测动作。已被匹配为任务必要重复的节点不会被过滤。

**C 的实质性错误必须影响内容分。** 明确用错误颜色/对象描述选择或操作、错误目标/数量/必要前提，或由误读实际算式得到碰巧正确答案，会使对应动作绑定失效；同一错误动作不再额外复制一个 FP。无关的非操作说明作为诊断。明确的“the tile/it”指代操作应继承此前候选选择描述；提取证据中的 `attribute_sources` 记录先前节点与逐字选择引文，评分器验证值、来源及先后位置；继承仅支持先前已声明的同名非空字符串或有限 JSON 数值，值与类型一致且有字面引文，不把 object/goal/condition 推论伪装成标量继承。独立重新指明“digit 8”的操作不自动继承之前颜色；匹配阶段不能凭真值添加属性。冻结节点用 `critical_fact_ids` 关联 `reference.grounded_facts`；机器可读的 `attribute/value` 冲突还会直接检查。

遮挡资格逐题冻结。真实免答对象不进分母，正确补充不加分；必答对象漏答记 0；捏造物体按题型扣分。坐标题补充免答对象时，仍须与该对象的真实中心相差不超过 2 厘米才能中性处理；错误坐标或重复输出按额外错误扣分，NaN 等无效数值不能绕过检查。物体存在可计数不表示符号可读或三维身份可绑定。

正常完成中的空答、拒答和经原回答证据确认的冲突、无效或答非所问内容记 0。固定 Judge 可返回 `candidate_invalid:true`、原因和原文精确引文，验证通过后冻结这个 0 分。评分器无法解析、Judge 无法确定语义、非法证据、API 缺测和 `pending` 真值保持 null；这些是评分未完成，不是模型失分。不允许从相互矛盾的候选答案中挑选有利答案。

数值/类别的来源检查同时读取引文所在的候选原文上下文，不能通过只引用 “4” 或 “blue” 去掉前面的否定或不确定表达。明确的 “There are not 4 digits.” 和 “I cannot tell whether it is blue.” 无须 Judge 就计 0；“not 3 but 4” 可提取正 4，不能提取被排除的 3。若 Judge 将其他不确定、范围或示例提取为确定答案，证据检查拒绝这份归一化，保留评分故障 null，而不把错误归一化当成模型正答。该守卫不接收标准答案。

`reference.required_pairs` 或多序列的 `required_pairs_by_sequence` 可冻结只比较可辨认的左右对。成员 F1 仍覆盖全部必答成员；另报告参考顺序对可观测覆盖。重复标签没有公开唯一实例标识时，不事后挑最有利的对应。

## 语义 Judge 与审计

确定性解析仅处理无歧义情况，其余交给配置固定的 Judge。数量、类别、序列、算式和三维坐标的 `normalize_value` 阶段只接收公开别名词表及输出结构，**不接收正确值、坐标真值、可见资格或免答划分**；真实值由后续确定性公式比较。坐标别名合并必答与免答对象，归一化数字还须在提交回答的精确引文中出现，可验证厘米/毫米换算。只有题目唯一指定目标时，裸 `[x,y,z]` 才可绑定该目标；多目标需要身份。

A/B 的原子语义事实用私有参考逐单位匹配；不接受 Judge 提供总体分数。C 先从问题、公开指令和回答提取计划，**提取阶段没有参考答案**；随后与冻结方案匹配并检查关键事实。不同来源节点间已提取的明确先后关系必须保留，不能在看过参考后删除或反转；同一宏步骤内可展开其语义蕴含的依赖。展开节点可省略源宏的不相关局部字段，源属性仍是关键约束的权威；同名局部值不能改写，省略不能掩盖错误选择器或前提。每个正匹配必须给出原回答精确引文（JSON 字符串或 quote 对象）。Judge 无需计算字符偏移：唯一逐字引文可确定性对齐，审计记录保留原偏移及修复结果；引文不存在或多个位置无法唯一定位时阻止评分。实体引用、宏展开来源或一对一对应错误也会阻止评分。

仅当阶段一 `text_en` 本身是原文唯一逐字操作句、包含原 `source.span` 且不重叠其他来源时，展开引文可使用这段完整操作句，并记录来源扩展审计。`attribute_sources` 的 `{source_id,quote}` 可机械转换为 `{source_id,span}`，不能改引用内容。除显式指代外，selector/quantity 可继承同一句开头明确的 “For every/each …” 循环头；同名标量、值与类型、逐字来源及先后位置仍须一致，中间有句号、分号、另一个循环、条件分支或评论前缀则不能按此规则继承。color/number 等不因此放宽。

接口兼容 HTTPS Chat Completions。配置仅含 endpoint/model/参数、环境变量名和账户锁路径；实际密钥只通过环境读入内存，不写配置、日志或缓存。凭据回显、模型身份不符、截断、工具调用及非法 JSON 会阻止该题判分。没有自动重试语义 Judge，也不允许为改善分数重新抽样。

生产配置必须复用模型 runner 的 `account_lock`，默认最小请求间隔 5 秒。共同的 `<account_lock>.start-time` 在拿到锁后读写；原锁文件文本不变。可用 `request_state_path` 显式指定同一时间记录。温度样例为 1；无需假设未试过的温度 0 对 MiniMax 可用。

`--judge-cache` 缓存第一个经过全部证据及公式校验的合法阶段结果。键包含契约、回答/阶段输入、固定配置和完整 Judge 提示版本的哈希；失败结果不缓存，已有证据不可覆盖。缓存锁防止重复请求；重跑同一回答重放原结果。改变题库、回答、提示或 Judge 配置会生成不同的缓存键。

## 运行

在 `gpt-as-policy` 根目录：

```sh
python -B -m unittest \
  hybrid_rollout.robodojo.vqa_formal.test_scoring \
  hybrid_rollout.robodojo.vqa_formal.test_transport -q

python -B -m hybrid_rollout.robodojo.vqa_formal.cli \
  --manifest /absolute/path/private_grading_manifest.json \
  --predictions /absolute/path/predictions.jsonl \
  --output /absolute/path/new_grading_run/graded.json \
  --judge-config /absolute/path/judge_config.json \
  --judge-cache /absolute/path/private_judge_cache
```

配置字段示例（路径需与实际 runner 一致）：

```json
{
  "model": "MiniMax-M3.1-Flash-Preview",
  "endpoint": "https://api.minimax.cn/v1/chat/completions",
  "key_env": "MINIMAX_API_KEY",
  "temperature": 1,
  "reasoning_effort": "high",
  "max_completion_tokens": 8192,
  "timeout_seconds": 600,
  "json_response_format": false,
  "account_lock": "/absolute/path/shared-account.lock",
  "minimum_interval_seconds": 5
}
```

不传 Judge 时只运行确定性判分；其他题明确为 `normalization_pending`。`--judge-fixtures` 为离线模拟，不会启动网络请求；其结果带 `judge_mode="offline_fixture"`，不能标为线上 Judge 校准通过。新的输出路径必须不存在，保护历史结果。

## 正式汇总门槛

先在固定可评分 layout 上对每题等权平均，再对同任务、同能力组的题等权平均，再对任务内能力组等权平均，最后对 25 任务等权平均。主要输出 A/B/C；`(A+B+C)/3` 为本项目辅助 VQA 总分，并非原论文的原生指标。诊断指标不加权。

全量计划可评分题必须全部得到合法得分，且所有任务能力组均可评分、25任务各20layout范围一致，才允许输出正式 A/B/C/总分。缺失结果、资格待定或整个计划组无法评分都会阻止正式分数，**不会重分配到剩下题目**。CLI 完整通过返回 0；有待补评分时仍保存诊断报告并返回 2。

本地测试环境为 Python 3.13；新增包只依赖标准库与现有 pilot 公式，不安装依赖、不修改旧模型接口或历史用户文件。测试临时目录由 `TemporaryDirectory` 清理；运行结果和 Judge 缓存按指定私有目录保留。

全题库离线接线验收入口为 harness 下 `artifacts/vqa-formal-20261012/validation/scorer_integration/run_contract_fixtures.py`。它检查全部私有契约，对每种非坐标题模板测试正确、漏答、错误和部分正确，并对每个可评分 layout 的正确参考作回放。语义证据由明确标记的 mock 提供，报告保留 `semantic_accuracy_calibrated=false`；真实坐标尚未完成冻结时不会构造假的坐标真值，也不会放行正式汇总。
