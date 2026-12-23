#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
rg_risk_register.py -- 智能贸易风险登记册：可能性 × 影响 × 可控性

给六类风险打分（1-5），算风险值 = 可能性 × 影响，再用可控性决定「先做什么」。
对应课件：模块八 §2 风险地图
依赖：无
"""

# (风险, 可能性, 影响, 可控性 1-5 越高越可控)
RISKS = [
    ('数据与隐私', 3, 5, 4),
    ('知识产权', 4, 4, 4),
    ('AI 输出', 4, 3, 5),
    ('跨境合规', 3, 5, 2),
    ('合同', 3, 4, 3),
    ('支付与信用', 3, 4, 2),
]


def demo():
    print('=== 智能贸易风险登记册 ===')
    print('风险值 = 可能性 × 影响（1--5）；可控性越高，越能用流程解决\n')
    print('  %-12s %6s %6s %8s %8s %s' % ('风险', '可能性', '影响', '风险值', '可控性', '建议'))
    rows = []
    for name, p, i, c in RISKS:
        score = p * i
        rows.append((name, score, c))
        if score >= 16:
            adv = '立刻处理'
        elif score >= 10:
            adv = '制定预案'
        else:
            adv = '接受并记录'
        print('  %-12s %6d %6d %8d %8d %s' % (name, p, i, score, c, adv))
    print()
    rows.sort(key=lambda r: -r[1])
    print('--- 按风险值排序 ---')
    for k, (n, s, c) in enumerate(rows, 1):
        print('  %d. %-12s %2d 分  可控性 %d' % (k, n, s, c))
    print()
    hi = [r for r in rows if r[1] >= 16]
    print('--- 需要立刻处理（风险值 >= 16）---')
    for n, s, c in hi:
        tactic = '流程可解' if c >= 4 else '要靠转移／合规投入'
        print('  %-12s %2d 分  可控性 %d -> %s' % (n, s, c, tactic))
    print()
    print('结论：')
    print('  1) 风险值最高的不是「最吓人的」，是「可能性 × 影响」最大的。')
    print('  2) 可控性高的（如 AI 输出）用流程解决；可控性低的要靠合同与保险。')
    print('  3) 每条风险都要有一个「风险所有者」——本表最后一列应填人名。')
    return rows


if __name__ == '__main__':
    demo()
