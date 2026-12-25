# -*- coding: utf-8 -*-
"""
标定精度测试工具 (离线计算, 不驱动机械臂)

用途
----
验证当前标定数据能否把"相机中心"和"标定刀尖"准确送到二维码中心, 并评估标定精度。

测试流程(场景模板)
------------------
1) 人工把机械臂移动到一个"相机中心不在二维码中心"的位置, 在该位置识别二维码,
   记录: 机械臂位姿 x/y/z/u/v/w  +  二维码视觉坐标
2) 运行本工具 -> 输出两组目标位姿:
   [场景1] 让"相机中心"落到二维码中心 的机械臂 TCP 位姿   (= 二次识别定位)
   [场景2] 让"标定刀尖"落到二维码中心 的机械臂 TCP 位姿   (= 夹取点 clamp_point)
3) 按输出位姿移动机械臂, 复看二维码: 若视觉坐标读数接近 0, 说明标定精度达标
4) 多姿态一致性校验(可选): 用 >=2 个不同位姿看同一个二维码, 若算出的二维码世界
   坐标彼此接近, 说明标定自洽; 若散布较大, 说明相机参数精度不足。

相机参数支持两种模式(见下方 USE_W_BASED_CALIB):
  - 单一组: 全姿态共用一套 (vector1, vectorA)
  - 按w分档: 按 ident_euler['w'] 就近选取三组(锚点 w=+90/0/-90)之一, 不做插值
GetRealPoint 与 GetTwiceIdentPoint 共用同一套选取逻辑, 保证场景1与场景2一致。

用法
----
    python calib_test.py

接口在下方 [用户接口] 区, 全部参数由使用者填写, 无需改动其它代码。
本工具不发送任何机械臂指令。
"""

import math
import copy
import logging
import sys

import numpy as np


# ============================================================================
# [用户接口] 以下参数由使用者提供
# ============================================================================

# ---------------------------------------------------------------- 1. 标定数据
# 与 robot.py 保持一致; 改标定后请同步这里, 否则测试结果无意义

# (a) 单一组标定: USE_W_BASED_CALIB=False 时使用
VECTOR_A = np.array([[0.0057, -0.0400,  1.0088],
                     [-1.0063,  0.0302,  0.0089],
                     [-0.0186, -1.0127, -0.0306]])   # 相机->工具 旋转矩阵(config.vectorA)
VECTOR1 = np.array([-79.663, 30.927, 458.7])          # 相机偏移(robot.py action 2)

# (b) 按机械臂 w 姿态分别标定的三组参数: USE_W_BASED_CALIB=True 时使用
#     选取规则: 按 ident_euler['w'] 与各锚点 w 的"角距离"就近取一组(不做插值)
#     注: 原始标定表给出的是 x10 形式(如 10.226), 此处已除10归一, 与 vectorA 同量纲
USE_W_BASED_CALIB = True
CAM_CALIB = [
    {'w': 90.0,
     'T': np.array([-84.233, 33.591, 455.752]),
     'A': np.array([[-0.0010, -0.0239,  1.0131],
                    [-1.0149,  0.0190, -0.0020],
                    [-0.0138, -1.0119, -0.0184]])},
    {'w': 0.0,
     'T': np.array([-95.184, 35.130, 463.055]),
     'A': np.array([[ 0.0211, -0.0353,  1.0336],
                    [-1.0144,  0.0010, -0.0012],
                    [-0.0169, -1.0141, -0.0328]])},
    {'w': -90.0,
     'T': np.array([-88.055, 26.717, 463.930]),
     'A': np.array([[ 0.0043, -0.0238,  1.0226],
                    [-1.0063,  0.0166,  0.0104],
                    [-0.0152, -1.0147, -0.0364]])},
]

BLADE_TIP = {                                          # 标定刀尖 vector10
    # 2026-10-07: 改为"针尖定点旋转"反解出的统一值(左右为同一物理刀尖, 不再分开)
    'left':  np.array([314.206, 13.578, 304.247]),   # carton_dir==0
    'right': np.array([314.206, 13.578, 304.247]),   # carton_dir==1 (与左侧统一)
    # 旧值(现场按切缝位置分别微调, 保留备查):
    # 'left':  np.array([314.29237485, 16.19118739, 301.24587833]),
    # 'right': np.array([309.29237485, 19.0048,     304.0899]),
}

# ------------------------------------------------------- 2. 二维码观测(可多条)
# pose      : 看二维码时机械臂 TCP 位姿 {'x','y','z','u','v','w'}  (mm/deg)
# qr_visual : 二维码视觉坐标, 用 Management 存储形式(已做 x/y互换+全取负);
#             若你的视觉直接给原始相机坐标, 见下方 VIS_ALREADY_SWAPPED 开关
OBSERVATIONS = [
    {
        'name': '观测1',
        'pose': {'x': 583.0, 'y': 1101.0, 'z': 135.0, 'u': 0.0, 'v': 90.0, 'w': 0.0},
        'qr_visual': np.array([-179.3, -37.2, -1044.0]),
    },
    # 想用多个位姿做一致性校验, 就再复制一段填不同位姿(x相同/不同都行)
    # {
    #     'name': '观测2',
    #     'pose': {'x': 583.0, 'y': 1101.0, 'z': 235.0, 'u': 0.0, 'v': 90.0, 'w': 0.0},
    #     'qr_visual': np.array([-179.0, -37.0, -944.0]),
    # },
]

# 视觉坐标是否已经是"原始相机坐标"(未经 x/y互换+取负)
#   False = 与 Management.py 一致(默认), 本工具会自动还原
#   True  = 视觉直接给原始坐标, 跳过还原步骤
VIS_ALREADY_SWAPPED = False

# ------------------------------------------------------------- 3. 场景1 参数
# 二次识别: 相机中心落到二维码中心
SCENE1_TWICE_EULER = {'u': 0.0, 'v': 90.0, 'w': 0.0}   # 二次识别时的姿态 uvw (由你提供)
SCENE1_TWICE_HIGHT = 450.0                              # 识别高度 (mm), 由你提供
SCENE1_Z_CLAMP_MAX = None      # 输出 z 上限; robot.py 用 1250, 设 None 表示不限幅

# ------------------------------------------------------------- 4. 场景2 参数
# 标定刀尖落到二维码中心
SCENE2_TIP_EULER = {'u': 0.0, 'v': 90.0, 'w': 0.0}      # 刀尖验证姿态 uvw (由你提供)
SCENE2_TIP_SIDE = 'left'                                # 'left' / 'right', 选用哪套刀尖标定

# ------------------------------------------------------------- 5. 其它
LOG_FILE = 'calib_test.log'    # 日志文件, 便于回溯
REPORT_SENSITIVITY = True      # 是否输出灵敏度(标定精度评估)

# ============================================================================
# 以下为实现, 无需修改
# ============================================================================

VIS_COORD_TO_RAW = np.array([[0, -1, 0],
                             [-1, 0, 0],
                             [0, 0, -1]])   # 还原 Management 的 x/y互换+取负 (自逆矩阵)


def revolve(euler, vector):
    """与 robot.py 完全一致: R = Rz(w) @ Ry(v) @ Rx(u), 返回 R @ vector"""
    vector2 = vector.T
    u = euler['u'] / 180 * math.pi
    v = euler['v'] / 180 * math.pi
    w = euler['w'] / 180 * math.pi

    a = np.array([[1, 0, 0],
                  [0, math.cos(u), -math.sin(u)],
                  [0, math.sin(u), math.cos(u)]])
    b = np.array([[math.cos(v), 0, math.sin(v)],
                  [0, 1, 0],
                  [-math.sin(v), 0, math.cos(v)]])
    c = np.array([[math.cos(w), -math.sin(w), 0],
                  [math.sin(w), math.cos(w), 0],
                  [0, 0, 1]])

    d = np.dot(c, b)
    d = np.dot(d, a)
    e = d @ vector2
    return e.T


def ang_dist(a, b):
    """两个角度的最小夹角(度), 结果范围 [0,180]; 处理绕圈"""
    return abs(((a - b + 180.0) % 360.0) - 180.0)


def pick_camera_calib(ident_euler):
    """按 ident_euler['w'] 与各锚点 w 的角距离, 就近选取一组标定; 返回该组 dict"""
    w = float(ident_euler['w'])
    return min(CAM_CALIB, key=lambda c: ang_dist(w, c['w']))


def resolve_cam_calib(ident_euler, camera_T=None):
    """返回本次使用的 (camera_T, vectorA)
    USE_W_BASED_CALIB=True  -> 按 ident_euler['w'] 就近选一组(忽略入参 camera_T)
    USE_W_BASED_CALIB=False -> 用入参 camera_T(未给则 VECTOR1) 与 VECTOR_A
    """
    if USE_W_BASED_CALIB:
        e = pick_camera_calib(ident_euler)
        return e['T'], e['A']
    return (VECTOR1 if camera_T is None else camera_T), VECTOR_A


def real_point_with(ident_point, visual_coordinate, ident_euler, cam_T, vector_a):
    """显式给定 (cam_T, vector_a) 的 GetRealPoint 内核, 供灵敏度分析扰动用"""
    visual_raw = VIS_COORD_TO_RAW @ visual_coordinate
    return ident_point + revolve(ident_euler, cam_T) + revolve(ident_euler, vector_a @ visual_raw)


def GetRealPoint(ident_point, visual_coordinate, ident_euler, camera_T=None):
    """物体世界坐标 = 识别点 + 相机偏移(旋转后) + 视觉偏移(旋转后), 与 robot.py 一致"""
    cam_T, vector_a = resolve_cam_calib(ident_euler, camera_T)
    return copy.deepcopy(real_point_with(ident_point, visual_coordinate, ident_euler, cam_T, vector_a))


def GetThePinchPoint(real_point, clamp_euler, clamp_T):
    """夹取点(刀尖落到 real_point 时法兰应到的位置), 与 robot.py 一致"""
    clamp_T_R = revolve(clamp_euler, clamp_T)
    clamp_point = real_point - clamp_T_R
    return copy.deepcopy(clamp_point)


def GetTwiceIdentPoint(real_point, camera_T, ident_euler, hight):
    """二次识别点(相机中心落到 real_point 时法兰应到的位置), 与 robot.py 一致"""
    cam_T, vector_a = resolve_cam_calib(ident_euler, camera_T)
    vector_target = revolve(ident_euler, vector_a @ np.array([0, 0, hight]))
    camera_T_R = revolve(ident_euler, cam_T)
    twice_ident_point = real_point - vector_target - camera_T_R
    return copy.deepcopy(twice_ident_point)


def fmt_v(v):
    return f"[{v[0]:.3f}, {v[1]:.3f}, {v[2]:.3f}]"


def setup_logger():
    logger = logging.getLogger('calib_test')
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter('[%(asctime)s] %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
    fh = logging.FileHandler(LOG_FILE, mode='a', encoding='utf-8')
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def check_inputs(log):
    """基本输入校验, 避免拿着错误参数跑出误导性结果"""
    ok = True
    if len(OBSERVATIONS) == 0:
        log.error("输入校验失败: OBSERVATIONS 为空, 请至少提供一条二维码观测")
        ok = False
    for obs in OBSERVATIONS:
        for k in ('x', 'y', 'z', 'u', 'v', 'w'):
            if k not in obs.get('pose', {}):
                log.error(f"输入校验失败: {obs.get('name')} 的 pose 缺少键 '{k}'")
                ok = False
        if 'qr_visual' not in obs or len(np.asarray(obs['qr_visual'])) != 3:
            log.error(f"输入校验失败: {obs.get('name')} 的 qr_visual 必须是长度3的向量")
            ok = False
    if SCENE1_TWICE_HIGHT <= 0:
        log.error(f"输入校验失败: SCENE1_TWICE_HIGHT={SCENE1_TWICE_HIGHT} 必须大于0")
        ok = False
    if SCENE2_TIP_SIDE not in BLADE_TIP:
        log.error(f"输入校验失败: SCENE2_TIP_SIDE='{SCENE2_TIP_SIDE}' 不在 {list(BLADE_TIP.keys())}")
        ok = False
    if USE_W_BASED_CALIB and len(CAM_CALIB) == 0:
        log.error("输入校验失败: USE_W_BASED_CALIB=True 但 CAM_CALIB 为空")
        ok = False
    return ok


def solve_observation(obs, log):
    """对一条观测求: 二维码世界坐标 + 场景1 + 场景2"""
    pose = obs['pose']
    ident_point = np.array([pose['x'], pose['y'], pose['z']])
    ident_euler = {'u': pose['u'], 'v': pose['v'], 'w': pose['w']}
    qr_visual = np.asarray(obs['qr_visual'], dtype=float)
    if VIS_ALREADY_SWAPPED:
        qr_visual = VIS_COORD_TO_RAW @ qr_visual   # 原始坐标 -> Management存储形式

    log.info(f"--- {obs['name']} ---")
    log.info(f"  识别时机械臂位姿: x={pose['x']:.3f} y={pose['y']:.3f} z={pose['z']:.3f} "
             f"u={pose['u']:.3f} v={pose['v']:.3f} w={pose['w']:.3f}")
    log.info(f"  二维码视觉坐标: {fmt_v(qr_visual)}")

    if USE_W_BASED_CALIB:
        pick = pick_camera_calib(ident_euler)
        log.info(f"  按w就近选取标定: ident_euler.w={ident_euler['w']:.3f} -> 锚点w={pick['w']:.1f}"
                 f"   T={fmt_v(pick['T'])}")
    else:
        log.info(f"  使用单一组标定: T={fmt_v(VECTOR1)}")

    real_point = GetRealPoint(ident_point, qr_visual, ident_euler)
    log.info(f"  => 二维码世界坐标 real_point = {fmt_v(real_point)}")

    # ---------- 场景1: 相机中心落到二维码中心 ----------
    e1 = {'u': SCENE1_TWICE_EULER['u'], 'v': SCENE1_TWICE_EULER['v'], 'w': SCENE1_TWICE_EULER['w']}
    twice_ident_point = GetTwiceIdentPoint(real_point, None, e1, SCENE1_TWICE_HIGHT)
    if SCENE1_Z_CLAMP_MAX is not None and twice_ident_point[2] > SCENE1_Z_CLAMP_MAX:
        log.info(f"  场景1 z 限幅: {twice_ident_point[2]:.3f} -> {SCENE1_Z_CLAMP_MAX} (robot.py 约束)")
        twice_ident_point[2] = SCENE1_Z_CLAMP_MAX
    log.info(f"[场景1] 二次识别定位(TCP): x={twice_ident_point[0]:.3f} y={twice_ident_point[1]:.3f} "
             f"z={twice_ident_point[2]:.3f} u={e1['u']:.3f} v={e1['v']:.3f} w={e1['w']:.3f}")
    # 闭环: 走到该点后, 相机中心应回到 real_point (用 e1 对应的那组标定)
    e1_T, e1_A = resolve_cam_calib(e1)
    cam_center = twice_ident_point + revolve(e1, e1_T) + revolve(e1, e1_A @ np.array([0, 0, SCENE1_TWICE_HIGHT]))
    log.info(f"         闭环校验 相机中心={fmt_v(cam_center)} 与 real_point 误差={np.linalg.norm(cam_center - real_point):.6f} mm")

    # ---------- 场景2: 标定刀尖落到二维码中心 ----------
    e2 = {'u': SCENE2_TIP_EULER['u'], 'v': SCENE2_TIP_EULER['v'], 'w': SCENE2_TIP_EULER['w']}
    tip = BLADE_TIP[SCENE2_TIP_SIDE]
    clamp_point = GetThePinchPoint(real_point, e2, tip)
    log.info(f"[场景2] 刀尖对准二维码(TCP): x={clamp_point[0]:.3f} y={clamp_point[1]:.3f} "
             f"z={clamp_point[2]:.3f} u={e2['u']:.3f} v={e2['v']:.3f} w={e2['w']:.3f}"
             f"   (刀尖标定={SCENE2_TIP_SIDE})")
    # 闭环: 走到该点后, 刀尖应回到 real_point
    tip_world = clamp_point + revolve(e2, tip)
    log.info(f"         闭环校验 刀尖={fmt_v(tip_world)} 与 real_point 误差={np.linalg.norm(tip_world - real_point):.6f} mm")

    return real_point, twice_ident_point, clamp_point


def report_sensitivity(log):
    """标定精度评估: 视觉坐标/相机偏移各偏1mm时, 输出位姿变化多少mm"""
    log.info("--- 标定精度评估(输入偏1mm -> 输出位移) ---")
    pose = OBSERVATIONS[0]['pose']
    ident_point = np.array([pose['x'], pose['y'], pose['z']])
    ident_euler = {'u': pose['u'], 'v': pose['v'], 'w': pose['w']}
    qr_visual = np.asarray(OBSERVATIONS[0]['qr_visual'], dtype=float)
    if VIS_ALREADY_SWAPPED:
        qr_visual = VIS_COORD_TO_RAW @ qr_visual

    cam_T, vector_a = resolve_cam_calib(ident_euler)
    base = real_point_with(ident_point, qr_visual, ident_euler, cam_T, vector_a)
    for axis, idx in (('视觉x', 0), ('视觉y', 1), ('视觉z', 2)):
        pert = qr_visual.copy()
        pert[idx] += 1.0
        d = real_point_with(ident_point, pert, ident_euler, cam_T, vector_a) - base
        log.info(f"  {axis} +1mm -> 二维码世界坐标位移 {np.linalg.norm(d):.4f} mm  (分量 {fmt_v(d)})")
    for axis, idx in (('相机偏移x', 0), ('相机偏移y', 1), ('相机偏移z', 2)):
        pert = cam_T.copy()
        pert[idx] += 1.0
        d = real_point_with(ident_point, qr_visual, ident_euler, pert, vector_a) - base
        log.info(f"  {axis} +1mm -> 二维码世界坐标位移 {np.linalg.norm(d):.4f} mm  (分量 {fmt_v(d)})")
    log.info("  说明: 视觉各轴缩放若明显偏离 1.000, 则该组旋转矩阵标定有偏差;")
    log.info("        该系数即'视觉读数误差 -> 实际定位误差'的放大倍数。")


def report_consistency(real_points, log):
    """多姿态一致性: 同一二维码用不同位姿观测, 世界坐标应彼此接近"""
    if len(real_points) < 2:
        log.info("--- 多姿态一致性校验: 观测数<2, 跳过 ---")
        log.info("    建议用2个以上不同位姿看同一二维码, 才能评估标定精度")
        return
    arr = np.array(real_points)
    spread = arr.max(axis=0) - arr.min(axis=0)
    center = arr.mean(axis=0)
    log.info(f"--- 多姿态一致性校验({len(real_points)}条观测) ---")
    log.info(f"  二维码世界坐标均值 = {fmt_v(center)}")
    log.info(f"  各轴极差           = {fmt_v(spread)}")
    log.info(f"  最大点位偏差       = {np.linalg.norm(arr - center, axis=1).max():.3f} mm")
    if np.linalg.norm(arr - center, axis=1).max() <= 3.0:
        log.info("  结论: 一致性良好(<=3mm), 标定精度可用")
    else:
        log.info("  结论: 散布偏大(>3mm), 说明 vectorA/vector1 或机械臂重复精度不足, 建议重新标定")


def main():
    log = setup_logger()
    log.info("=" * 78)
    log.info("标定精度测试 开始 (离线计算, 不驱动机械臂)")
    log.info(f"  标定模式: {'按w就近选取(共%d组)' % len(CAM_CALIB) if USE_W_BASED_CALIB else '单一组'}")
    if USE_W_BASED_CALIB:
        for c in CAM_CALIB:
            log.info(f"    锚点 w={c['w']:>5.1f}  T={fmt_v(c['T'])}")
    else:
        log.info(f"    vectorA={np.round(VECTOR_A, 4).tolist()}")
        log.info(f"    vector1={fmt_v(VECTOR1)}")
    log.info(f"  刀尖标定 {SCENE2_TIP_SIDE}: {fmt_v(BLADE_TIP[SCENE2_TIP_SIDE])}")

    if not check_inputs(log):
        log.error("参数校验不通过, 已中止")
        return 1

    real_points = []
    for obs in OBSERVATIONS:
        rp, _, _ = solve_observation(obs, log)
        real_points.append(rp)

    report_consistency(real_points, log)

    if REPORT_SENSITIVITY:
        report_sensitivity(log)

    log.info("标定精度测试 结束")
    log.info("=" * 78)
    return 0


if __name__ == '__main__':
    sys.exit(main())
