#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
rg_bias_audit.py -- 算法偏见审计：按群体看通过率

给一个自动审核模型的结果，按两个群体算通过率、差异影响比（DIR）
与机会（在「本来合格」的人群中通过的差异）。
对应课件：模块八 §10 技术伦理、算法偏见与消费者权益
依赖：numpy
"""
import numpy as np

RNG = np.random.default_rng(21)
N = 2000


def to_ratio(a, b):
    return a / b if b else float('nan')


def demo():
    print('=== 算法偏见审计 ===')
    # 两个群体：A（多数）、B（少数）；真实收益相同
    group = np.array(['A'] * int(N * 0.7) + ['B'] * (N - int(N * 0.7)))
    rng = RNG
    # 真实「合格」（由标签决定）：两组相同 60%
    qualified = rng.random(N) < 0.6
    # 模型通过率：对 B 有轻微系统性不利
    p_pass = np.where(group == 'A', 0.75, 0.62)
    passed = rng.random(N) < p_pass

    print('总样本 %d（A %d 人，B %d 人）\n' % (
        N, (group == 'A').sum(), (group == 'B').sum()))

    print('--- 总体通过率 ---')
    for g in ('A', 'B'):
        m = group == g
        print('  %s 组：通过率 %.1f%%（%d/%d）' % (
            g, passed[m].mean() * 100, passed[m].sum(), m.sum()))

    pa = passed[group == 'A'].mean()
    pb = passed[group == 'B'].mean()
    dir_ = to_ratio(pb, pa)
    print('\n  差异影响比 DIR = %.2f' % dir_)
    print('  （经验参考：低于 0.8 可能构成不利影响）')
    print('  结论：%s' % ('存在差异，需排查' if dir_ < 0.8 else '差异在经验阈值内'))

    print('\n--- 机会均等：在「本来合格」的人中 ---')
    for g in ('A', 'B'):
        m = (group == g) & qualified
        print('  %s 组合格者通过率 %.1f%%（%d/%d）' % (
            g, passed[m].mean() * 100, passed[m].sum(), m.sum()))
    qa = passed[(group == 'A') & qualified].mean()
    qb = passed[(group == 'B') & qualified].mean()
    print('  合格者通过率之比 = %.2f' % to_ratio(qb, qa))

    print('\n--- 错误率对比 ---')
    fa = ((group == 'A') & ~qualified & passed).sum() / max(((group == 'A') & ~qualified).sum(), 1)
    fb = ((group == 'B') & ~qualified & passed).sum() / max(((group == 'B') & ~qualified).sum(), 1)
    print('  A 组假阳性率 %.1f%%；B 组假阳性率 %.1f%%' % (fa * 100, fb * 100))

    print('\n结论：')
    print('  1) 只报「总体准确率」会掩盖某个群体的系统性失败。')
    print('  2) 差异影响比 < 0.8 要排查——可能是代理变量在起作用。')
    print('  3) 「删掉性别字段」不等于没有偏见，要看分组结果。')
    print('  4) 审计要留痕，上线前后各做一次。')
    return dir_


if __name__ == '__main__':
    demo()
