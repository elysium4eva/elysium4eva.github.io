#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
sc_twin_sim.py -- 数字孪生最小可跑：仓库收货排队的离散事件仿真

用泊松到达 + 指数服务，模拟 2 个收货台在「日均 100 单」与
「日均 140 单」下的等待时长，并演示「加 1 个台」能省多少。
对应课件：模块七 §4 供应链数字孪生
依赖：标准库（heapq / random / statistics）
"""
import heapq
import random
import statistics

SHIFT_HOURS = 8.0        # 每日作业时段
SERVICE_MIN = 6.0        # 每单收货服务时长（分钟，均值）
C = 2                    # 收货台数量
N = 3000                 # 模拟到达的单数


def simulate(lam_per_hour, mu_per_hour, c, n=N, seed=1):
    """M/M/c 离散事件仿真：事件堆只存「台位空闲时间」。"""
    rng = random.Random(seed)
    # 1) 生成到达时刻
    arrivals, t = [], 0.0
    for _ in range(n):
        t += rng.expovariate(lam_per_hour)
        arrivals.append(t)
    # 2) 逐个到达：等最早就空的台位
    free = [0.0] * c
    heapq.heapify(free)
    waits, service_sum, last_end = [], 0.0, 0.0
    for at in arrivals:
        s = heapq.heappop(free)
        start = max(at, s)
        waits.append(start - at)
        st = rng.expovariate(mu_per_hour)
        service_sum += st
        end = start + st
        last_end = max(last_end, end)
        heapq.heappush(free, end)
    horizon = last_end - arrivals[0]
    return {
        'avg_wait_min': statistics.mean(waits) * 60,
        'p95_wait_min': sorted(waits)[int(n * 0.95)] * 60,
        'util': service_sum / (c * horizon),
        'throughput_per_day': n / (horizon / 24.0),
        'avg_queue': sum(waits) / horizon,
        'horizon_h': horizon,
    }


def demo():
    mu = 60.0 / SERVICE_MIN          # 每小时能服务多少单（一个台）
    print('=== 数字孪生最小可跑：仓库收货排队 ===')
    print('作业时段 %.0f 小时/天；服务时长均值 %.0f 分钟；收货台 %d 个；模拟 %d 单'
          % (SHIFT_HOURS, SERVICE_MIN, C, N))
    print('单台产能 = %.1f 单/小时\n' % mu)

    scenarios = [
        ('基准：日均 100 单（2 台）', 100 / SHIFT_HOURS, C),
        ('加压：日均 140 单（2 台）', 140 / SHIFT_HOURS, C),
        ('加压 + 加 1 台（3 台）', 140 / SHIFT_HOURS, C + 1),
    ]
    print('%-26s %10s %10s %10s %10s' % ('情景', '平均等待分', 'P95 等待分', '利用率', '平均队列'))
    results = []
    for name, lam, c in scenarios:
        r = simulate(lam, mu, c)
        results.append((name, r))
        print('%-26s %10.1f %10.1f %9.0f%% %10.1f'
              % (name, r['avg_wait_min'], r['p95_wait_min'], r['util'] * 100, r['avg_queue']))

    print('\n--- 读法 ---')
    a, b, c_ = (r for _, r in results)
    print('  到单量 +40%%：平均等待 %.1f -> %.1f 分钟' % (a['avg_wait_min'], b['avg_wait_min']))
    print('  加 1 个台：平均等待 %.1f -> %.1f 分钟' % (b['avg_wait_min'], c_['avg_wait_min']))
    print('  利用率 %.0f%% -> %.0f%% -> %.0f%%：效率与等待是一对矛盾'
          % (a['util'] * 100, b['util'] * 100, c_['util'] * 100))
    print('\n  结论：')
    print('  1) 到单量 +40%，等待时长涨得比 40% 多得多——排队是非线性的。')
    print('  2) 利用率接近 100% 意味着没有缓冲，一点波动就爆仓。')
    print('  3) 加 1 个台，等待大幅下降，代价是利用率下降（人力闲置）。')
    print('  4) 这就是「沙盘试错」：先在模型里比较，再去真实仓里改。')
    print('\n注意：本模型只演示机制，参数为教学示意；真实决策前必须用实测数据校准。')


if __name__ == '__main__':
    demo()
