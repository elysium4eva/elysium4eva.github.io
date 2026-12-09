#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
sc_eta_predict.py -- ETA 预测与动态阈值预警

用某线路的历史时效分布算 ETA 与区间，并以「超过 P90」作为动态阈值预警。
对应课件：模块七 §3 物流可视化 / §7 异常预警
依赖：numpy
"""
import numpy as np

RNG = np.random.default_rng(3)
# 双峰：多数 8-11 天，少数卡关 18-25 天
HIST = np.concatenate([RNG.normal(9.5, 1.2, 352), RNG.normal(21.0, 3.0, 48)]).clip(4, None)
ORDERS = [('A-1001', 3), ('A-1002', 7), ('A-1003', 12), ('A-1004', 18), ('A-1005', 26)]


def demo():
    print('=== ETA 预测与异常预警 ===')
    print('历史 %d 单：均值 %.2f，中位 %.2f 天' % (len(HIST), HIST.mean(), np.median(HIST)))
    p20, p50, p90, p95 = np.percentile(HIST, [20, 50, 90, 95])
    print('  P20 %.1f｜P50 %.1f｜P90 %.1f｜P95 %.1f 天\n' % (p20, p50, p90, p95))

    print('--- 静态阈值 vs 动态阈值 ---')
    print('  静态：超过 15 天算异常')
    print('  动态：超过该线路 P90（%.1f 天）算偏离\n' % p90)

    print('--- 五个在途订单 ---')
    print('  %-8s %6s %8s %12s %8s %s' % ('订单', '已用', 'ETA', '区间', '剩余', '预警'))
    for oid, el in ORDERS:
        rem = max(p50 - el, 0.2)
        lo, hi = max(p20 - el, 0.2), max(p95 - el, 0.5)
        print('  %-8s %6d %8.1f %12s %8.1f %s' % (
            oid, el, el + rem, '%.1f~%.1f' % (el + lo, el + hi), rem,
            '触发（超 P90）' if el > p90 else '正常'))

    print('\n--- 为什么用动态阈值 ---')
    print('  A-1004 已用 %d 天：对快线路算慢，对本线路其实正常（P50 %.1f）。' % (ORDERS[3][1], p50))
    print('  全公司统一「15 天」，会漏掉快线路的真异常、误报慢线路。\n')

    print('--- 阈值与报警量 ---')
    print('  %-8s %8s %12s' % ('阈值', '报警单数', '历史超阈占比'))
    for thr in (12, 15, 18, 22):
        print('  %-8d %8d %11.0f%%' % (
            thr, sum(1 for _, e in ORDERS if e > thr), (HIST > thr).mean() * 100))

    print('\n结论：')
    print('  1) ETA 应是区间而非点——历史分布是双峰的。')
    print('  2) 绝对阈值抓不到「比平时慢」，动态分位数才抓得到。')
    print('  3) 阈值越松误报越多、漏报越少；漏报代价更高，故宁可偏松。')
    return p90


if __name__ == '__main__':
    demo()
