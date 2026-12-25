# -*- coding: utf-8 -*-
"""
挂纱机械臂(2号臂)标定测试程序 (离线计算, 不驱动机械臂)

用途
----
1) 用"识别位姿 + 视觉读数"反算二维码世界坐标 real_point
2) 输出三种目标姿态下 相机中心 / 夹爪刀尖 落到二维码中心所需的 TCP 位姿
3) 闭环校验 + 同组内三姿态一致性对比

标定分档规则 (2026-12-17 现场标定)
--------------------------------
y<=0 : 按 w 就近选 y<0 三档 (锚点 w=-90 / 0 / 90)
y>0  : 按 w 就近选 y>0 三档 (锚点 w=-180 / -90 / 90)
欧拉约定与现场一致: R = Rz(w) @ Ry(v) @ Rx(u)
计算函数直接调用 src11.19/calculation.py, 与上位机同源。
"""

import math
import os
import sys

import numpy as np

np.set_printoptions(precision=4, suppress=True)

CALC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src11.19')
sys.path.insert(0, CALC_DIR)
from calculation import calculation          # noqa: E402

# ============================================================================
# [用户接口]
# ============================================================================

# 夹爪刀尖偏移
CLAMP_T = np.array([140.310, 15.465, 164.347])

# 相机标定表: 组名 -> (camera_T, RotationMatrix)
CAM_CALIB = {
    # ---- y <= 0 : 按 w 分三档 (2026-12-17 重新标定) ----
    'y<0,w=0': (np.array([35.431, 33.780, 223.218]),
                np.array([[ 0.0006, 0.0106,  1.0084],
                          [-1.0327, 0.0048, -0.0037],
                          [-0.0146, -1.0165,-0.0144]])),
    'y<0,w=90': (np.array([29.451, 37.977, 217.110]),
                 np.array([[ 0.0066, 0.0225,  1.0179],
                           [-1.0117, 0.0097, -0.0097],
                           [ 0.0049, -1.0157,-0.0014]])),
    'y<0,w=-90': (np.array([33.482, 31.317, 219.510]),
                  np.array([[-0.0010, 0.0185,  1.0065],
                            [-1.0086, 0.0269, -0.0181],
                            [-0.0347, -1.0198, 0.0049]])),
    # ---- y > 0 : 按 w 分三档 ----
    'y>0,w=90': (np.array([39.138, 37.207, 215.349]),
                 np.array([[-0.003,  0.013,  0.985],
                           [-1.005,  0.003, -0.012],
                           [-0.011, -1.019,  0.007]])),
    'y>0,w=-90': (np.array([37.6717, 32.3619, 214.0594]),
                  np.array([[ 0.00325, 0.0092,  0.98522],
                            [-1.0054,  0.02383,-0.00281],
                            [-0.03449,-1.02828, 0.00914]])),
    'y>0,w=-180': (np.array([38.4637, 35.6691, 198.082]),
                   np.array([[ 0.0009, -0.0087, 0.9937],
                             [-1.011,   0.0291,-0.0095],
                             [-0.0316, -1.029,  0.046 ]])),
}

ANCHORS = {
    'y<0': ((-90.0, 'y<0,w=-90'), (0.0, 'y<0,w=0'), (90.0, 'y<0,w=90')),
    'y>0': ((-180.0, 'y>0,w=-180'), (-90.0, 'y>0,w=-90'), (90.0, 'y>0,w=90')),
}

# 观测: 识别位姿 + 视觉读数(原始相机坐标) + 要算的目标姿态
OBSERVATION = {
    'ident': {'x': 62.122, 'y': -719.187, 'z': 620.554, 'u': 90, 'v': 90, 'w': -90},
    'visual': np.array([8.0, 56.0, 449.0]),
}
TARGET_WS = (-90, 0, 90)
TWICE_HIGHTS = (350.0, 450.0)     # 场景1 识别高度

# ============================================================================
# 实现
# ============================================================================

def norm180(a):
    return (a + 180.0) % 360.0 - 180.0


def pick_calib(y, w):
    """按物体世界坐标 y 与姿态 w 就近选组"""
    side = 'y<0' if y <= 0 else 'y>0'
    best, bestd = None, 1e9
    for anchor, name in ANCHORS[side]:
        d = abs(norm180(w - anchor))
        if d < bestd:
            best, bestd = name, d
    return best


def euler(d):
    return {'u': float(d['u']), 'v': float(d['v']), 'w': float(d['w'])}


def real_point(cal, ident, raw, e):
    name = pick_calib(ident[1], e['w'])
    T, A = CAM_CALIB[name]
    p = cal.GetRealPoint(ident, raw, e, T, A)
    name2 = pick_calib(p[1], e['w'])
    if name2 != name:
        T, A = CAM_CALIB[name2]
        p = cal.GetRealPoint(ident, raw, e, T, A)
        name = name2
    return p, name


def main():
    cal = calculation(CAM_CALIB['y<0,w=0'][1])

    ident = np.array([OBSERVATION['ident']['x'], OBSERVATION['ident']['y'],
                      OBSERVATION['ident']['z']])
    ei = euler(OBSERVATION['ident'])
    raw = np.asarray(OBSERVATION['visual'], dtype=float)

    real, used = real_point(cal, ident, raw, ei)
    print("识别姿态 u=%.1f v=%.1f w=%.1f" % (ei['u'], ei['v'], ei['w']))
    print("视觉读数 raw = %s" % raw)
    print("识别用组     = %s" % used)
    print("二维码世界坐标 real_point = [%.4f, %.4f, %.4f]" % tuple(real))
    print("real y = %.3f -> %s" % (real[1], '按 w 就近选组' if real[1] > 0 else 'y<0 按 w 就近选组'))
    print()

    for h in TWICE_HIGHTS:
        print("=" * 88)
        print("场景1  相机中心落到二维码中心   h = %g mm" % h)
        for w in TARGET_WS:
            name = pick_calib(real[1], w)
            T, A = CAM_CALIB[name]
            e = {'u': 90.0, 'v': 90.0, 'w': float(w)}
            tw = cal.GetTwiceIdentPoint(real, T, e, h, A)
            back = tw + cal.revolve(e, T) + cal.revolve(e, A @ np.array([0.0, 0.0, h]))
            print("  w=%5d -> x=%9.3f  y=%9.3f  z=%9.3f   [%-11s] 残差=%.6f"
                  % (w, tw[0], tw[1], tw[2], name, np.linalg.norm(back - real)))
        print()

    print("=" * 88)
    print("场景2  夹爪刀尖落到二维码中心   clamp_T=%s" % np.round(CLAMP_T, 3))
    for w in TARGET_WS:
        name = pick_calib(real[1], w)
        e = {'u': 90.0, 'v': 90.0, 'w': float(w)}
        pg = cal.GetThePinchPoint(real, e, CLAMP_T)
        print("  w=%5d -> x=%9.3f  y=%9.3f  z=%9.3f   [%s]" % (w, pg[0], pg[1], pg[2], name))

    print()
    print("=" * 88)
    print("识别位回算校验")
    T1, A1 = CAM_CALIB[used]
    rev = real - cal.revolve(ei, T1) - cal.revolve(ei, A1 @ raw)
    print("  回算 = %s   与实测差 = %s" % (np.round(rev, 4), np.round(rev - ident, 4)))

    print()
    print("=" * 88)
    print("同侧三档一致性 (同一 raw, 仅切换标定组)")
    for side in ('y<0', 'y>0'):
        pts = []
        for _, name in ANCHORS[side]:
            T, A = CAM_CALIB[name]
            pts.append(cal.revolve(ei, T) + cal.revolve(ei, A @ raw))
        pts = np.array(pts)
        span = pts.max(axis=0) - pts.min(axis=0)
        dmax = max(np.linalg.norm(pts[i] - pts[j]) for i in range(3) for j in range(i + 1, 3))
        print("  %-4s 极差=%s  最大点距=%.3f mm" % (side, np.round(span, 3), dmax))

    print()
    print("=" * 88)
    print("camera_T / 旋转矩阵列间夹角")
    for side in ('y<0', 'y>0'):
        names = [n for _, n in ANCHORS[side]]
        Ts = np.array([CAM_CALIB[n][0] for n in names])
        print("  %s camera_T 极差 = %s" % (side, np.round(Ts.max(axis=0) - Ts.min(axis=0), 3)))
        for i in range(3):
            for j in range(i + 1, 3):
                A1 = CAM_CALIB[names[i]][1]
                A2 = CAM_CALIB[names[j]][1]
                angs = []
                for c in range(3):
                    v1, v2 = A1[:, c], A2[:, c]
                    cs = float(v1 @ v2 / (np.linalg.norm(v1) * np.linalg.norm(v2)))
                    angs.append(math.degrees(math.acos(max(-1.0, min(1.0, cs)))))
                print("    %-11s vs %-11s 夹角=%s" % (names[i], names[j], np.round(angs, 3)))


if __name__ == '__main__':
    main()
