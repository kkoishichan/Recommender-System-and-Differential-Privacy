# v3：五部历史的 top-2 相似度（单点校准探索）

`scope: Calibration v3 post-v2 exploration` · `confirmation_evaluated: false`

候选池与前九席不变，仅替换第十席重排的 Qwen 信号。数值达线也不等于独立确认通过。
区间为 1,500 次用户 × 整次噪声交叉配对 bootstrap；净命中和 ΔnDCG 相对纯热度原排序。

| ε | 方法 | 恢复/百次 [95% CI] | ΔnDCG@10 [95% CI] | 净命中/百次 | 换位/百次 |
|---|---|---|---|---:|---:|
| 0.5 | qwen_original | 0.000 [0.000, 0.000] | -0.000011 [-0.000182, +0.000122] | +0.009 | 0.00 |
| 0.5 | qwen_joint20 | 1.000 [0.368, 1.791] | -0.001447 [-0.002984, +0.000254] | -2.171 | 68.97 |
| 0.5 | qwen_top2_joint20 | 1.068 [0.393, 1.855] | -0.000808 [-0.002474, +0.001117] | -1.222 | 70.53 |

ε=0.5 相对 v1 的配对差值：
- restored_per_100: +0.068376 [-0.581197, +0.654060]
- ndcg10: +0.000639 [-0.000615, +0.002131]
- hits_per_100: +0.948718 [-0.970726, +3.264957]
- swaps_per_100: +1.555556 [+0.200641, +2.927564]
- 恢复事件（同一噪声、用户、影片为一个事件）：{'new_recovery': 56, 'lost_recovery': 48, 'shared_recovery': 69}
- 联合数值目标：True；未做独立确认。

low_Q1_Q2：45 用户，4500 请求；{'qwen_joint20': {'recovery_events': 51, 'net_high_hits_vs_hot': -255, 'net_high_hits_vs_same_candidates': -255}, 'qwen_top2_joint20': {'recovery_events': 51, 'net_high_hits_vs_hot': -131, 'net_high_hits_vs_same_candidates': -131}}

high_Q4_Q5：49 用户，4900 请求；{'qwen_joint20': {'recovery_events': 43, 'net_high_hits_vs_hot': 55, 'net_high_hits_vs_same_candidates': 53}, 'qwen_top2_joint20': {'recovery_events': 60, 'net_high_hits_vs_hot': 73, 'net_high_hits_vs_same_candidates': 71}}

| 1 | qwen_original | 0.000 [0.000, 0.000] | +0.000022 [+0.000000, +0.000077] | +0.034 | 0.00 |
| 1 | qwen_joint20 | 0.521 [0.068, 1.133] | -0.001525 [-0.003436, +0.000535] | -2.179 | 70.85 |
| 1 | qwen_top2_joint20 | 0.795 [0.201, 1.513] | -0.000407 [-0.002460, +0.001845] | -0.530 | 72.76 |

ε=1 相对 v1 的配对差值：
- restored_per_100: +0.273504 [-0.089957, +0.794872]
- ndcg10: +0.001118 [-0.000328, +0.002900]
- hits_per_100: +1.649573 [-0.542949, +4.358974]
- swaps_per_100: +1.914530 [-0.068376, +4.081410]
- 恢复事件（同一噪声、用户、影片为一个事件）：{'new_recovery': 43, 'lost_recovery': 11, 'shared_recovery': 50}
- 联合数值目标：False；未做独立确认。

low_Q1_Q2：45 用户，4500 请求；{'qwen_joint20': {'recovery_events': 43, 'net_high_hits_vs_hot': -281, 'net_high_hits_vs_same_candidates': -281}, 'qwen_top2_joint20': {'recovery_events': 56, 'net_high_hits_vs_hot': -114, 'net_high_hits_vs_same_candidates': -114}}

high_Q4_Q5：49 用户，4900 请求；{'qwen_joint20': {'recovery_events': 13, 'net_high_hits_vs_hot': 99, 'net_high_hits_vs_same_candidates': 96}, 'qwen_top2_joint20': {'recovery_events': 18, 'net_high_hits_vs_hot': 134, 'net_high_hits_vs_same_candidates': 131}}

| 2 | qwen_original | 0.000 [0.000, 0.000] | +0.000005 [+0.000000, +0.000033] | +0.009 | 0.00 |
| 2 | qwen_joint20 | 0.120 [0.009, 0.308] | -0.001725 [-0.004414, +0.000883] | -2.214 | 71.34 |
| 2 | qwen_top2_joint20 | 0.316 [0.043, 0.692] | -0.000194 [-0.003002, +0.002752] | +0.120 | 73.00 |

ε=2 相对 v1 的配对差值：
- restored_per_100: +0.196581 [-0.017094, +0.547009]
- ndcg10: +0.001531 [-0.000264, +0.003574]
- hits_per_100: +2.333333 [-0.247863, +5.398077]
- swaps_per_100: +1.658120 [-0.987393, +4.513248]
- 恢复事件（同一噪声、用户、影片为一个事件）：{'new_recovery': 24, 'lost_recovery': 1, 'shared_recovery': 13}
- 联合数值目标：False；未做独立确认。

low_Q1_Q2：45 用户，4500 请求；{'qwen_joint20': {'recovery_events': 11, 'net_high_hits_vs_hot': -307, 'net_high_hits_vs_same_candidates': -307}, 'qwen_top2_joint20': {'recovery_events': 22, 'net_high_hits_vs_hot': -67, 'net_high_hits_vs_same_candidates': -67}}

high_Q4_Q5：49 用户，4900 请求；{'qwen_joint20': {'recovery_events': 3, 'net_high_hits_vs_hot': 130, 'net_high_hits_vs_same_candidates': 129}, 'qwen_top2_joint20': {'recovery_events': 3, 'net_high_hits_vs_hot': 164, 'net_high_hits_vs_same_candidates': 163}}

低/高组沿用 v2 ε=0.5 换位加权五分位边界（45/49 人）；它是事后描述性分组，不是因果证据。
未观测未来高分不等于不喜欢；所有 ε 和方法完整报告，结果出现后不调参。
