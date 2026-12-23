#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
rg_ai_review.py -- AI 输出抽样审核：通过率与逃逸率

模拟 200 条 AI 输出被抽样审核：算人工审核通过率、检出率，
以及「未抽到的错误」所占比例（逃逸率）。
对应课件：模块八 §11 内部治理：AI 审核机制
依赖：numpy
"""
import numpy as np

RNG = np.random.default_rng(12)
N = 200            # 总输出数
ERROR_RATE = 0.08  # 其中真实错误率
SAMPLE = 40        # 抽检数量


def demo():
    print('=== AI 输出抽样审核 ===')
    print('总输出 %d 条，真实错误率 %.0f%%，抽检 %d 条\n' % (N, ERROR_RATE * 100, SAMPLE))

    err = RNG.random(N) < ERROR_RATE
    idx = RNG.choice(N, SAMPLE, replace=False)
    sampled = idx[err[idx]]

    print('--- 抽检结果 ---')
    print('  抽检 %d 条，其中发现错误 %d 条' % (SAMPLE, len(sampled)))
    print('  抽检错误率 %.1f%%（真实 %.1f%%）' % (
        len(sampled) / SAMPLE * 100, ERROR_RATE * 100 if ERROR_RATE else 0))

    caught = len(sampled)
    total_err = int(err.sum())
    escape = total_err - caught
    print('  全量错误 %d 条，被抽到 %d 条，逃逸 %d 条（逃逸率 %.0f%%）' % (
        total_err, caught, escape, escape / total_err * 100 if total_err else 0))

    print('\n--- 抽检率与逃逸率（同一错误率下）---')
    print('  %-8s %-10s %-12s' % ('抽检数', '期望检出', '期望逃逸率'))
    for k in (10, 20, 40, 80, 120):
        exp = k * ERROR_RATE
        print('  %-8d %-10.1f %-12.0f%%' % (k, exp, (1 - k / N) * 100))
    print('\n  抽检越多，逃逸越少——但成本线性上升。')

    print('\n--- 按风险等级设抽检比例 ---')
    print('  一级（低风险）：只留日志，抽检 0%')
    print('  二级（中风险）：抽检 10%--20%')
    print('  三级（高风险）：人工 100% 复核')

    print('\n结论：')
    print('  1) 抽检只能降低逃逸，不能消除——所以高风险必须 100% 人工复核。')
    print('  2) 抽检率 20% 时，仍有约 80% 的错误不会被发现。')
    print('  3) 所以「分级授权」比「全量抽检」更现实：高风险全审，低风险靠抽检。')
    return len(sampled), escape


if __name__ == '__main__':
    demo()
