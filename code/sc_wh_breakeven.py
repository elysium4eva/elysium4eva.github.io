#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
sc_wh_breakeven.py -- 海外仓备货与直发的单均成本对比

对比直发与备货的单均成本，求临界滞销率与在库天数敏感性。
数据为教学示意值。
对应课件：模块七 §4 海外仓 / §13 实训
依赖：无
"""
AIR = 42.0 + 3.0 + 18.0          # 直发：空运 + 清关 + 末端
SEA_BATCH, SEA_FREIGHT = 800, 6400
SEA_LAST, WH_DAY, STOCK_DAYS = 12.0, 0.06, 45
DEAD_COST, UNIT_COST = 0.6, 55.0


def stock(dead_rate=0.05, days=STOCK_DAYS):
    head = SEA_FREIGHT / SEA_BATCH
    rent = WH_DAY * days
    dead = dead_rate * DEAD_COST * UNIT_COST
    return head + rent + dead + SEA_LAST, head, rent, dead


def demo():
    d = AIR
    s, head, rent, dead = stock()
    print('=== 海外仓：备货 vs 直发 ===')
    print('直发单均 = %.2f 元' % d)
    print('备货单均 = 头程 %.2f + 仓租 %.2f + 滞销 %.2f + 尾程 %.2f = %.2f 元\n'
          % (head, rent, dead, SEA_LAST, s))
    print('--- 单均成本与销量无关（头程已按批量摊薄）---')
    print('  备货每件省 %.2f 元，所以真正的约束不是成本，是「卖不动」。\n' % (d - s))

    print('--- 滞销率敏感性 ---')
    print('  %-8s %10s %10s %8s' % ('滞销率', '备货单均', '直发单均', '谁更省'))
    for r in (0.02, 0.05, 0.10, 0.20, 0.35):
        sc, *_ = stock(dead_rate=r)
        print('  %-8.0f%% %10.2f %10.2f %8s' % (r * 100, sc, d, '备货' if sc < d else '直发'))

    fixed = head + rent + SEA_LAST
    crit = (d - fixed) / (DEAD_COST * UNIT_COST)
    print('\n  临界滞销率 = %.1f%%（低于它备货更省）' % (crit * 100))

    print('\n--- 在库天数敏感性 ---')
    print('  %-10s %10s' % ('在库天数', '备货单均'))
    for days in (20, 45, 75, 120):
        sc, *_ = stock(days=days)
        print('  %-10d %10.2f' % (days, sc))

    print('\n结论：')
    print('  1) 备货与直发的单均差 %.2f 元，规模不是关键变量。' % (d - s))
    print('  2) 决定盈亏的是滞销率与在库天数，两者都由动销速度决定。')
    print('  3) 低单价 + 慢动销的商品，仓租与滞销会吃掉运费省下的钱。')
    return d, s, crit


if __name__ == '__main__':
    demo()
