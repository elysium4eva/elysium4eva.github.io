#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
rg_pii_scan.py -- PII 扫描与脱敏

用正则从一段客服对话里找出个人信息（手机号、邮箱、订单号、地址线索），
并按「最小必要」原则给出脱敏后的文本与统计。
对应课件：模块八 §3 数据安全与隐私保护
依赖：标准库 re
"""
import re

SAMPLES = [
    '我的手机号是 13800138000，邮箱 zhang@example.com，订单 A20240115001。',
    '请寄到广东省深圳市南山区科技园南路 8 号 3 栋 502。',
    '收货人张三，电话 139-1234-5678，订单号 2166789012345。',
]

RULES = [
    ('手机号', r'1[3-9]\d{9}'),
    ('手机号(带分隔)', r'1[3-9]\d[\s-]?\d{4}[\s-]?\d{4}'),
    ('邮箱', r'[\w.+-]+@[\w-]+\.[\w.]+'),
    ('订单号', r'[A-Z]?\d{11,16}'),
    ('身份证', r'\d{17}[\dXx]'),
    ('地址', r'[\u4e00-\u9fa5]{2,}(?:省|市|区|县)[\u4e00-\u9fa5\d\s-]{4,}'),
]


def mask(s):
    if len(s) <= 4:
        return '* ' * len(s)
    return s[:2] + '*' * (len(s) - 4) + s[-2:]


def demo():
    print('=== PII 扫描与脱敏 ===')
    for k, text in enumerate(SAMPLES, 1):
        print('\n样例 %d：%s' % (k, text))
        hits = []
        for name, pat in RULES:
            for m in re.finditer(pat, text):
                hits.append((name, m.group(0), m.start(), m.end()))
        if not hits:
            print('  未命中任何 PII')
            continue
        seen = set()
        for name, val, a, b in sorted(hits, key=lambda h: h[2]):
            if (a, b) in seen:
                continue
            seen.add((a, b))
            print('  命中 %-10s %-24s -> 脱敏为 %s' % (name, val[:24], mask(val)))
        # 替换
        out = text
        for name, val, a, b in sorted(hits, key=lambda h: -h[2]):
            out = out[:a] + mask(val) + out[b:]
        print('  脱敏后：%s' % out)

    print('\n统计：共扫描 %d 条，命中 %d 类规则。' % (len(SAMPLES), len(RULES)))
    print('结论：')
    print('  1) 正则能抓住结构化的 PII（手机号、邮箱、订单号），地址类需更复杂的规则。')
    print('  2) 「最小必要」= 不该收的字段一开始就别收，而不是收了再脱敏。')
    print('  3) 脱敏后的数据可用于分析，但不可逆地丢失了具体身份。')
    print('  4) 生产环境应使用成熟库（如 Presidio）并配合人工复核。')


if __name__ == '__main__':
    demo()
