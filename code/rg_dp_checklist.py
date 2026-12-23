#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
rg_dp_checklist.py -- 数据出境合规自检打分

把数据合规要求拆成检查项，给每项打分并算总分与「不合规项」。
对应课件：模块八 §6 跨境数据流动 / §7 国际监管
依赖：无
"""

# (检查项, 依据, 权重, 是否已做到)
ITEMS = [
    ('有数据分类分级清单', '数安法', 3, True),
    ('有个人信息处理告知与同意', '个保法', 3, True),
    ('做了最小必要审查', '个保法', 2, False),
    ('有数据出境的安全评估或标准合同', '出境规定', 3, False),
    ('有数据地图（知道数据在哪）', '良好实践', 2, True),
    ('有泄露响应预案', '网安法', 2, False),
    ('有员工数据使用培训', '良好实践', 1, True),
    ('有第三方数据共享协议', '个保法', 2, True),
]


def demo():
    print('=== 数据合规自检（满分 18）===')
    total = sum(w for _, _, w, _ in ITEMS)
    got = sum(w for _, _, w, ok in ITEMS if ok)
    print('  %-28s %-8s %4s %s' % ('检查项', '依据', '权重', '状态'))
    for name, basis, w, ok in ITEMS:
        print('  %-28s %-8s %4d %s' % (name, basis, w, '已做' if ok else '未做'))
    print('\n  得分 %d / %d = %.1f%%' % (got, total, got / total * 100))

    print('\n--- 未做到的项目（优先补这些）---')
    for name, basis, w, ok in ITEMS:
        if not ok:
            print('  [ ] %-26s 依据 %-8s 权重 %d' % (name, basis, w))

    print('\n--- 风险等级 ---')
    pct = got / total * 100
    if pct >= 90:
        lv = '低（可维持）'
    elif pct >= 70:
        lv = '中（要补项）'
    else:
        lv = '高（立即行动）'
    print('  %.0f%% -> %s' % (pct, lv))

    print('\n结论：')
    print('  1) 「未做」的项里，权重最高的要先补——本例是「数据出境评估」与「个人信息告知同意」。')
    print('  2) 自检只是第一步，关键是每项要有「责任人 + 留痕」。')
    print('  3) 权重是本例设定，实际应按你的业务与法域调整。')
    return got, total


if __name__ == '__main__':
    demo()
