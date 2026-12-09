#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
sc_route_plan.py -- 末端路径：分片区 + 最近邻 + 2-opt

20 个配送点，对比「按编号顺序」「最近邻」「最近邻+2-opt」的总里程，
并演示分片区的取舍。
对应课件：模块七 §6 路径优化与末端配送
依赖：numpy
"""
import numpy as np

RNG = np.random.default_rng(5)
N = 20
DEPOT = np.array([0.0, 0.0])
PTS = RNG.uniform(0, 10, (N, 2))


def d(a, b):
    return float(np.hypot(*(a - b)))


def length(order):
    t, cur = 0.0, DEPOT
    for i in order:
        t += d(cur, PTS[i])
        cur = PTS[i]
    return t + d(cur, DEPOT)


def nn(idx=None):
    unv = list(range(N)) if idx is None else list(idx)
    order, cur = [], DEPOT
    while unv:
        j = min(unv, key=lambda i: d(cur, PTS[i]))
        order.append(j)
        unv.remove(j)
        cur = PTS[j]
    return order


def two_opt(order, cap=30):
    best, imp, k = order[:], True, 0
    while imp and k < cap:
        imp, k = False, k + 1
        for i in range(1, len(best) - 1):
            for j in range(i + 1, len(best)):
                cand = best[:i] + best[i:j + 1][::-1] + best[j + 1:]
                if length(cand) < length(best) - 1e-9:
                    best, imp = cand, True
    return best


def demo():
    print('=== 末端路径规划：三种做法 ===')
    print('仓库 (0,0)；%d 个点，坐标 0--10\n' % N)
    l0 = length(list(range(N)))
    o1 = nn()
    l1 = length(o1)
    o2 = two_opt(o1)
    l2 = length(o2)
    print('  %-20s %10s %10s' % ('做法', '总里程', '相对基准'))
    print('  %-20s %10.2f %9.0f%%' % ('按编号顺序', l0, 100))
    print('  %-20s %10.2f %9.0f%%' % ('最近邻', l1, l1 / l0 * 100))
    print('  %-20s %10.2f %9.0f%%' % ('最近邻 + 2-opt', l2, l2 / l0 * 100))
    print('  最近邻改进 %.0f%%，2-opt 再改进 %.0f%%\n'
          % ((1 - l1 / l0) * 100, (1 - l2 / l1) * 100))

    left = [i for i in range(N) if PTS[i][0] < 5]
    right = [i for i in range(N) if PTS[i][0] >= 5]
    l3 = length(two_opt(nn(left), 20) + two_opt(nn(right), 20))
    print('--- 分片区（按 x 切两片，各跑 2-opt）---')
    print('  左片 %d 点，右片 %d 点' % (len(left), len(right)))
    print('  合计 %.2f，相对单条 %.2f，差 %+.0f%%' % (l3, l2, (l3 / l2 - 1) * 100))
    print('  分片不一定更短，它用里程换片区熟悉度与稳定性。\n')

    print('结论：')
    print('  1) 最近邻拿掉大部分浪费，2-opt 再补几个百分点。')
    print('  2) 20 个点时，人工按编号排线比最优多跑三到四成。')
    print('  3) 分片不一定缩短里程，但能提升派送稳定性。')
    print('  4) 真实场景必须用路网距离矩阵，直线距离过于乐观。')
    return l0, l1, l2


if __name__ == '__main__':
    demo()
