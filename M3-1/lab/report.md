# 提示评测报告

- 提供方：deepseek
- 模型：deepseek-flash
- 任务：data
- 次数：5
- 提示：prompt.md

| 次 | 结果 | ndvi_mean |
|---|---|---|
| 1 | ✓ 通过 | 0.0734 |
| 2 | ✓ 通过 | 0.0734 |
| 3 | ✓ 通过 | 0.0734 |
| 4 | ✓ 通过 | 0.0734 |
| 5 | ✓ 通过 | 0.0734 |

- 一致率 100%
- 通过率 100%
- 偏差 0.0000

## 一句结论

在「用户消息给出工具算好的中间量（n_cells=7968、nodata_n=132、NDVI 之和=584.8512）+ 提示只允许做一次除法 + schema 用 required/minimum/maximum/pattern 硬约束」的条件下是稳的：5 次全部通过 schema，ndvi_mean 逐位相同（0.0734），一致率 100%，偏差 0；在「只给题目、不给中间量」的条件下不稳：5 次全部栽在 required/type 上（本次报错 `'unknown' is not of type 'integer'`），模型是按「不确定就输出 unknown」的约束在守规矩，不是乱编——此时应提示与 schema 一起改：要么在用户消息里补数据，要么在 schema 里写明 unknown 支路。temperature=0 不保证逐位相同，兜底永远靠 schema 校验。
