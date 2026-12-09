#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
sc_fulfil_sim.py -- 履约时效仿真：从七环节到 OTD

给七个环节各自的时长分布，蒙特卡洛模拟一批订单的交付时间，
算准时交付率（OTD）、P90 交付时长、各环节对超时的贡献。
数据为教学示意值。
对应课件：模块七 §2 履约流程 / §13 实训
依赖：numpy
"""
import numpy as np

RNG = np.random.default_rng(7)
# (环节, 均值天, 标准差天, 是否可控)
STAGES = [('订单确认', 0.3, 0.1, True), ('备货拣配', 1.5, 0.6, True),
          ('出口报关', 1.2, 0.5, False), ('干线运输', 5.0, 1.5, False),
          ('进口清关', 3.0, 2.2, False), ('末端配送', 2.0, 0.8, False),
          ('签收售后', 0.2, 0.1, True)]
PROMISE, N = 12.0, 4000


def demo():
    print('=== 履约时效仿真 ===')
    print('七环节均值合计 %.2f 天；承诺 %g 天；模拟 %d 单\n'
          % (sum(s[1] for s in STAGES), PROMISE, N))
    smp = {n: RNG.normal(m, s, N).clip(0.05, None) for n, m, s, _ in STAGES}
    total = np.sum([smp[n] for n, *_ in STAGES], axis=0)
    otd = (total <= PROMISE).mean()
    p50, p90, p99 = np.percentile(total, [50, 90, 99])
    print('--- 交付时长 ---')
    print('  均值 %.2f，中位 %.2f，P90 %.2f，P99 %.2f' % (total.mean(), p50, p90, p99))
    print('  OTD（承诺 %g 天）= %.1f%%\n' % (PROMISE, otd * 100))

    bad = total > PROMISE
    print('--- 超时单里各环节的均值对比（天）---')
    print('  %-10s %8s %8s %8s' % ('环节', '未超时', '超时单', '差值'))
    rows = []
    for n, m, s, ctrl in STAGES:
        a = smp[n][~bad].mean() if (~bad).any() else 0.0
        b = smp[n][bad].mean() if bad.any() else 0.0
        rows.append((n, b - a, ctrl))
        print('  %-10s %8.2f %8.2f %+8.2f' % (n, a, b, b - a))
    rows.sort(key=lambda r: -r[1])
    print('\n--- 贡献排序 ---')
    for n, d, ctrl in rows:
        print('  %-10s %+6.2f 天  [%s]' % (n, d, '可控' if ctrl else '不可控'))

    print('\n--- 放宽承诺的效果 ---')
    for p in (10, 12, 14, 16):
        print('  承诺 %2d 天 -> OTD %.1f%%' % (p, (total <= p).mean() * 100))

    print('\n结论：')
    print('  1) OTD 由尾部决定，不由均值决定：均值 %.1f 天仍可能只有 %.0f%% 准时。'
          % (total.mean(), otd * 100))
    print('  2) 进口清关波动最大（sd 2.2 天），是超时首要来源。')
    print('  3) 可控环节优化收益有限，不可控环节只能靠预留缓冲。')
    return otd, p90


if __name__ == '__main__':
    demo()
