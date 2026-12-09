#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
sc_demand_forecast.py -- 需求预测与安全库存

同一组日销量序列，对比移动平均与指数平滑，算 MAPE／bias，
并按服务水平算安全库存。
对应课件：模块七 §5 需求预测与安全库存
依赖：numpy
"""
import numpy as np

RNG = np.random.default_rng(11)
DAYS, LEVEL, TREND, NOISE = 60, 120.0, 0.8, 18.0
Z = {'90%': 1.28, '95%': 1.65, '97.5%': 1.96, '99%': 2.33}


def series():
    t = np.arange(DAYS)
    return (LEVEL + TREND * t + RNG.normal(0, NOISE, DAYS)).clip(1, None)


def ma(x, n):
    return np.array([x[i - n:i].mean() for i in range(n, len(x))]), x[n:]


def es(x, a):
    pred, act, f = [], [], x[0]
    for i in range(1, len(x)):
        pred.append(f)
        act.append(x[i])
        f = a * x[i] + (1 - a) * f
    return np.array(pred), np.array(act)


def metrics(act, pred):
    return np.mean(np.abs((act - pred) / act)) * 100, np.mean(act - pred)


def demo():
    x = series()
    print('=== 需求预测与安全库存 ===')
    print('序列 %d 天，均值 %.1f，标准差 %.1f\n' % (len(x), x.mean(), x.std()))

    p, a = ma(x, 7)
    m, b = metrics(a, p)
    print('--- 移动平均 n=7 ---')
    print('  MAPE %.2f%%，bias %+.2f 件/天' % (m, b))

    print('--- 指数平滑 alpha 敏感性 ---')
    print('  %-8s %10s %10s' % ('alpha', 'MAPE', 'bias'))
    best = None
    for al in (0.1, 0.2, 0.3, 0.5, 0.8):
        pp, aa = es(x, al)
        mm, bb = metrics(aa, pp)
        print('  %-8.1f %9.2f%% %+10.2f' % (al, mm, bb))
        if best is None or mm < best[1]:
            best = (al, mm, bb)
    print('  -> 最优 alpha = %.1f\n' % best[0])

    print('--- 为什么两个指标要一起报 ---')
    print('  MAPE 看「错多少」，bias 看「往哪错」。本例 bias %+.2f，%s。'
          % (best[2], '系统性低估' if best[2] > 0 else '系统性高估'))
    print('  bias 连续多期同号，说明不是随机误差，要改方法或参数。\n')

    sd = x.std()
    print('--- 安全库存 SS = z * sigma_d * sqrt(L) ---')
    print('  sigma_d = %.2f 件/天' % sd)
    print('  %-8s %6s %10s %10s' % ('服务水平', 'z', 'L=7', 'L=14'))
    for k, z in Z.items():
        print('  %-8s %6.2f %10.1f %10.1f' % (k, z, z * sd * 7 ** .5, z * sd * 14 ** .5))
    print('\n  注意：L 从 7 到 14 天，安全库存只涨约 1.41 倍（sqrt 关系），不是翻倍。')

    print('\n结论：')
    print('  1) 指数平滑通常优于移动平均，但要调 alpha。')
    print('  2) 服务水平 90% -> 99%，安全库存涨约 82%。')
    print('  3) 安全库存随补货周期平方根增长，不是线性增长。')
    return m, best


if __name__ == '__main__':
    demo()
