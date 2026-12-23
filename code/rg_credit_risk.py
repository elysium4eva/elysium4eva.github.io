#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
rg_credit_risk.py -- 信用风险：评分卡、DPD 分档与预期损失

给 8 个客户按付款历史打分，按 DPD 分档，并算预期损失 EL = PD × LGD × EAD。
对应课件：模块八 §9 支付风险与信用风险
依赖：numpy
"""

# (客户, 历史付款天数均值, 逾期次数, 订单规模元, 所在国别风险 1-3)
CUSTOMERS = [
    ('C01', 0, 0, 50000, 1),
    ('C02', 2, 1, 80000, 1),
    ('C03', 10, 2, 120000, 2),
    ('C04', 30, 3, 60000, 2),
    ('C05', 60, 4, 90000, 3),
    ('C06', 5, 0, 200000, 1),
    ('C07', 45, 2, 150000, 2),
    ('C08', 90, 5, 40000, 3),
]

DPD_BUCKETS = [(0, 30, '正常'), (31, 60, '关注'), (61, 90, '次级'), (91, 9999, '可疑/损失')]
LGD = 0.55      # 违约损失率


def score(avg_dpd, late_cnt, amount, country):
    """简化评分卡：分数越低风险越高（0-100）。"""
    s = 100
    s -= min(avg_dpd / 2.0, 40)      # 逾期天数
    s -= late_cnt * 6                # 逾期次数
    s -= (country - 1) * 10          # 国别风险
    s += min(amount / 100000 * 5, 10)  # 规模大更稳定
    return max(0, min(100, round(s, 1)))


def demo():
    print('=== 信用风险：评分卡 + DPD + 预期损失 ===')
    print('LGD = %.0f%%；EL = PD × LGD × EAD\n' % (LGD * 100))
    print('  %-6s %8s %6s %8s %6s %8s %8s' % (
        '客户', '均逾期天', '逾期次', '敞口(元)', '评分', 'PD', 'EL(元)'))

    rows = []
    for cid, dpd, late, amt, ctry in CUSTOMERS:
        sc = score(dpd, late, amt, ctry)
        # 极简映射：分值越高 PD 越低
        pd_ = max(0.01, min(0.5, (100 - sc) / 200.0))
        el = pd_ * LGD * amt
        rows.append((cid, dpd, sc, pd_, el))
        print('  %-6s %8d %6d %8d %6.1f %8.1f%% %8.0f' % (
            cid, dpd, late, amt, sc, pd_ * 100, el))

    print('\n--- DPD 分档 ---')
    for lo, hi, name in DPD_BUCKETS:
        ids = [r[0] for r in rows if lo <= r[1] <= hi]
        print('  %-8s (%d--%d 天)：%s' % (name, lo, hi, '、'.join(ids) if ids else '无'))

    total_el = sum(r[4] for r in rows)
    total_ead = sum(c[3] for c in CUSTOMERS)
    print('\n总敞口 %.0f 元，预期损失 %.0f 元（%.1f%%）' % (
        total_ead, total_el, total_el / total_ead * 100))

    print('\n--- 分层对策 ---')
    for cid, dpd, sc, pd_, el in sorted(rows, key=lambda r: r[2]):
        if sc < 40:
            act = '要求预付或信用证'
        elif sc < 70:
            act = '缩短账期、加强催收'
        else:
            act = '可给正常账期'
        print('  %-4s 评分 %5.1f -> %s' % (cid, sc, act))

    print('\n结论：')
    print('  1) 评分越低 PD 越高、EL 越大——风险被量化后才能分层。')
    print('  2) 低分客户要求预付或信用证，高分客户可给账期。')
    print('  3) 若所有客户用同一种支付方式，等于没有做信用分层。')
    return total_el


if __name__ == '__main__':
    demo()
