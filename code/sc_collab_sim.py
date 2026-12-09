#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
sc_collab_sim.py -- 集中式 vs 分散式补货：牛鞭效应仿真

四级供应链，对比「只看下游订单」与「共享真实需求」两种规则下
订单波动的放大倍数与平均库存。
对应课件：模块七 §10 多主体协同的数据共享与决策优化
依赖：numpy
"""
import numpy as np

RNG = np.random.default_rng(9)
DAYS = 120
LV = ['零售商', '批发商', '分销商', '工厂']
DEMAND = (np.full(DAYS, 50.0) + RNG.normal(0, 5, DAYS)).clip(1, None)
DEMAND[60:] += 25.0


def simulate(central):
    orders = {l: np.zeros(DAYS) for l in LV}
    inv = {l: np.zeros(DAYS) for l in LV}
    for t in range(1, DAYS):
        for k, lv in enumerate(LV):
            if central or k == 0:
                sig = DEMAND[t - 1]
            else:
                sig = orders[LV[k - 1]][t - 1]
            gap = sig * 2.0 - inv[lv][t - 1]
            orders[lv][t] = max(0.0, orders[lv][t - 1] + 0.35 * gap)
            use = orders[LV[k - 1]][t] if k > 0 else DEMAND[t]
            inv[lv][t] = max(0.0, inv[lv][t - 1] + orders[lv][t] - use)
    return orders, inv


def report(tag, orders, inv, base):
    print('--- %s ---' % tag)
    print('  %-8s %12s %10s %10s' % ('层级', '订单标准差', '相对终端', '平均库存'))
    for lv in LV:
        sd = orders[lv][1:].std()
        print('  %-8s %12.2f %9.2f倍 %10.1f' % (lv, sd, sd / base, inv[lv][1:].mean()))


def demo():
    base = DEMAND.std()
    print('=== 集中式 vs 分散式：牛鞭效应 ===')
    print('终端需求均值 %.1f，标准差 %.2f，第 60 天跳变 +25\n' % (DEMAND.mean(), base))

    o1, i1 = simulate(False)
    report('分散式（只看下游订单）', o1, i1, base)
    o2, i2 = simulate(True)
    report('\n集中式（共享真实需求）', o2, i2, base)

    r1 = o1['工厂'][1:].std() / o1['零售商'][1:].std()
    r2 = o2['工厂'][1:].std() / o2['零售商'][1:].std()
    print('\n--- 放大倍数（工厂/零售商）---')
    print('  分散式 %.2f 倍；集中式 %.2f 倍；改善约 %.0f%%'
          % (r1, r2, (1 - r2 / r1) * 100 if r1 else 0))

    print('\n--- 平均库存对比 ---')
    for lv in LV:
        print('  %-8s 分散 %8.1f  集中 %8.1f  差 %+8.1f' % (
            lv, i1[lv][1:].mean(), i2[lv][1:].mean(),
            i2[lv][1:].mean() - i1[lv][1:].mean()))

    print('\n结论：')
    print('  1) 分散式下需求波动逐级放大，这就是牛鞭效应。')
    print('  2) 让上游看到真实终端需求，能把放大倍数压下来。')
    print('  3) 代价是上游要看下游 POS 数据——这正是共享谈判的焦点。')
    print('  4) 折中：只共享需求区间或库存分级，也能拿到大部分收益。')
    return r1, r2


if __name__ == '__main__':
    demo()
