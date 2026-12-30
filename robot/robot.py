import copy
from re import L
import numpy as np
import math
import random
from _socket import *
from threading import Thread ,Timer
import datetime
import threading
import time
import config
from datetime import datetime
from scipy import stats
from RCSnew import RCSServer,RobotData


"""
    获取机械臂动作步骤
    函数名：getStep()  
"""

def getStep():
    try:
        if len(config.links) == 0:
            return False
        for link in config.links:
            if link['State'] == True:
               return link
        return False
    except Exception as e:
        # config.log.logger.info('SCARA Error:' + str(e.args))
        pass
"""
    函数名：SendSCARA()  
    发送指定数据和对应动作处理
"""
def SendSCARA(link):
    if link == None:
        return
    #if link == None:
    #    return
    #0计数器确认位置；1中间变量M0；2下发坐标；3下发速度；4获取当前坐标让机械臂到n托盘或n缓存区识别点；5开始；6结束；7PLC机械臂夹爪
    # 确认位置
    if link['typeID'] == 0:
        if config.scara.GetPostion():
            if config.currentPos['ID'] >= link['minID'] and config.currentPos["ID"] <= link['maxID']:
                link['State'] = False

    #中间变量M0
    if link['typeID'] == 1:
        if config.scara.modifyOutput(link):
            link['State'] = False
    #下发坐标
    if link['typeID'] == 2:
        if config.scara.rewriteDataList(link):
            link['State'] = False
    #下发速度
    if link['typeID'] == 3:
        if config.scara.setSpeed(link):
            link['State'] = False
    #获取当前坐标让机械臂到n托盘或n缓存区识别点
    if link['typeID'] == 4:
        finalLinks=[]
        if config.scara.GetPostion():
            link['State'] = False
    #开始
    if link['typeID'] == 5:
        if config.scara.startButton():
            link['State'] = False
    #结束
    if link['typeID'] == 6:
        if config.scara.stopButton():
            link['State'] = False
    #设置计数器
    if link['typeID'] == 7:
        if config.scara.modifyCounter(link):
            link['State'] = False

    if link['typeID'] == 8:
        config.log.logger.info("typeID = 8")
        if config.scara.rewriteDataListStr(link):#识别下发轨迹
            link['State'] = False

    if link['typeID'] == 9:
        if config.manageConn.Visual_box_postion():#识别箱体位置
            link['State'] = False

    if link['typeID'] == 10:
        if config.manageConn.Visual_spindle_pos(): #识别中缝点
            link['State'] = False

    if link['typeID'] == 11:
        if config.manageConn.Visual_spindle_pos2(link):#识别识别切缝
            link['State'] = False

    if link['typeID'] == 12:
        if config.manageConn.getAllSpindlePostion():#识别全局纱锭
            link['State'] = False
    if link['typeID'] == 13:
        if config.manageConn.getSingleSpindlePostion():#识别单个纱锭
            link['State'] = False
    if link['typeID'] == 14:
         if config.manageConn.putVis():#识别放置位置上是否有东西
            link['State'] = False
    if link['typeID'] == 15:
         if config.manageConn.getPutPostion(link):#识别放置位置
            link['State'] = False
    if link['typeID'] == 16:
         if config.manageConn.getBoxLeafPostion(link):#识别第二第三页
            link['State'] = False
    if link['typeID'] == 17:
         if config.manageConn.getGrabPostion(link):#识别纸箱抓取位置
            link['State'] = False
    if link['typeID'] == 18:
         if config.manageConn.getBarcodePostion(link):#识别二维码
            link['State'] = False
    if link['typeID'] == 19:
         if config.manageConn.getPalletCenterPostion():#识别托盘中心
            link['State'] = False
"""
函数名：MainRun()  
定时器主函数
"""
def MainRun():
    while True:        
        link = getStep()
        if link != False:
            SendSCARA(link)        
        time.sleep(0.01)

"""
函数名：ReplacePalletInit()  
更换托盘初始化
"""
def ReplacePalletInit(num):
    if num == 0:
        return
    
"""
函数名：SendPackage()  
发送指定数据
"""
def SendPackage():
    now =  time.time()
    if abs(now - config.HeartTime) >= config.HeartbeatCycle:
        config.HeartTime = time.time()
        config.rcs.Heartbeat()

"""
函数名：MainRunmanageConn()  
连接上位机
"""
def RCSConn():
    #global manageConn
    #manageConn = ManagementConnect(config.ServerHost, config.ServerPort)
    #config.manageConn.start()
    while True:
        time.sleep(5)
        try:
            SendPackage();
            time.sleep(0.01)
        except Exception as e:
            print("MainRun Error:" + str(e.args))

def RCS(stateList3, stateList4, robot, robot2,A):
    stateList3 -= 1
    stateList4 += 1
    robot.cc += 1
    robot2.cc = robot.cc
    if robot.stateList1 == "empty" and 0 < stateList3 < A:
        robot.stateList1 = "half_full"
        robot2.stateList1 = robot.stateList1
    if robot.stateList1 == "empty" and stateList3 >= A:
        robot.stateList1 = "full"
        robot2.stateList1 = robot.stateList1
    if robot.stateList1 == "full" and 0 < stateList3 < A:
        robot.stateList1 = "half_full"
        robot2.stateList1 = robot.stateList1
    if robot.stateList1 == "full" and stateList3 == 0:
        robot.stateList1 = "empty"
        robot2.stateList1 = robot.stateList1
    if robot.stateList1 == "half_full" and stateList3 == 0:
        robot.stateList1 = "empty"
        robot2.stateList1 = robot.stateList1
    if robot.stateList1 == "half_full" and stateList3 >= A:
        robot.stateList1 = "full"
        robot2.stateList1 = robot.stateList1

    if robot.stateList2 == "empty" and 0 < stateList4 < A:
        robot.stateList2 = "half_full"
        robot2.stateList2 = robot.stateList2
    if robot.stateList2 == "empty" and stateList4 >= A:
        robot.stateList2 = "full"
        robot2.stateList2 = robot.stateList2
    if robot.stateList2 == "full" and 0 < stateList4 < A:
        robot.stateList2 = "half_full"
        robot2.stateList2 = robot.stateList2
    if robot.stateList2 == "full" and stateList4 == 0:
        robot.stateList2 = "empty"
        robot2.stateList2 = robot.stateList2
    if robot.stateList2 == "half_full" and stateList4 == 0:
        robot.stateList2 = "empty"
        robot2.stateList2 = robot.stateList2
    if robot.stateList2 == "half_full" and stateList4 >= A:
        robot.stateList2 = "full"
        robot2.stateList2 = robot.stateList2

    return stateList3,stateList4


def revolve(euler,vector):
    vector2 =vector.T
    u = euler['u'] / 180 * math.pi
    v = euler['v'] / 180 * math.pi
    w = euler['w'] / 180 * math.pi

    a = np.array([[1,0,0],[0,math.cos(u),-math.sin(u)],[0,math.sin(u),math.cos(u)]])
    b = np.array([[math.cos(v),0,math.sin(v)],[0,1,0],[-math.sin(v),0,math.cos(v)]])
    c = np.array([[math.cos(w),-math.sin(w),0],[math.sin(w),math.cos(w),0],[0,0,1]])

    d = np.dot(c, b)
    d = np.dot(d, a)
    e = d@vector2
     
    return e.T


def rotation_matrix(euler):
    u = euler['u'] / 180 * math.pi
    v = euler['v'] / 180 * math.pi
    w = euler['w'] / 180 * math.pi

    a = np.array([[1,0,0],[0,math.cos(u),-math.sin(u)],[0,math.sin(u),math.cos(u)]])
    b = np.array([[math.cos(v),0,math.sin(v)],[0,1,0],[-math.sin(v),0,math.cos(v)]])
    c = np.array([[math.cos(w),-math.sin(w),0],[math.sin(w),math.cos(w),0],[0,0,1]])

    d = np.dot(c, b)
    d = np.dot(d, a)

    return d

def exchange3(euler_tar,vector_tar):
    JS = []
    a = np.array([169.588,0.498,494.6])#(X1ecc,-Y1ecc,Z)
    b = np.array([0,0,730.870])        #(0,0,L23)
    c = np.array([826.042,0,99.301])   #(L34b,0,L34a)
    d = np.array([164.00,0,0])         #(L56,0,0)
    d2 = np.array([0,0,164.00])        #(0,0,L56)
    P2 = vector_tar - revolve(euler_tar,d2)

    J1 = math.atan2(vector_tar[1],vector_tar[0])/math.pi*180
    return J1

def inverse_solution(euler_tar,vector_tar):
    JS = []
    # a = np.array([0,0,494.6])
    # b = np.array([0,0,730.870])
    # c = np.array([826.042,0,99.301])
    # d = np.array([117.000,0,0])
    # d2 = np.array([0,0,117.000])
    a = np.array([169.588,0.498,494.6])#(X1ecc,-Y1ecc,Z)
    # a = np.array([169.588,0.498,494.6])#(X1ecc,-Y1ecc,Z)
    b = np.array([0,0,730.870])        #(0,0,L23)
    c = np.array([826.042,0,99.301])   #(L34b,0,L34a)
    d = np.array([164.00,0,0])         #(L56,0,0)
    d2 = np.array([0,0,164.00])        #(0,0,L56)

    P2 = vector_tar - revolve(euler_tar,d2)
    P2_L = (P2[0]**2+P2[1]**2)**0.5
    P2_angle = math.atan2(P2[1],P2[0])/math.pi*180
    # P2_der_angle = math.asin(a[1]/P2_L)/math.pi*180
    # 防止除以零和asin域外错误
    if P2_L < 0.001:
        config.log.logger.warning(f"route_planning: P2_L过小({P2_L})，避免除以零")
        P2_der_angle = 0
    else:
        asin_arg = a[1]/P2_L
        # 限制asin参数在[-1,1]范围内
        if asin_arg > 1:
            asin_arg = 1
        elif asin_arg < -1:
            asin_arg = -1
        P2_der_angle = math.asin(asin_arg)/math.pi*180

    J1 = P2_angle - P2_der_angle

    P1 = revolve({'u':0,'v':0,'w':J1},a)
    P3 = P2-P1

    h = P3[2]
    l = (P3[0]**2 + P3[1]**2)**0.5

    l1 = b[2]
    l2 = (c[0]**2+c[2]**2)**0.5
    l3 = (P3[0]**2+P3[1]**2+P3[2]**2)**0.5

    if (l1+l2<l3) or (l1+l3<l2) or (l2+l3<l1):
        return False,"Error1"

    angle1 = math.acos((l2**2 + l3**2 -l1**2)/(2*l2*l3))/math.pi*180
    angle2 = math.acos((l1**2 + l3**2 -l2**2)/(2*l1*l3))/math.pi*180
    angle3 = math.acos((l1**2 + l2**2 -l3**2)/(2*l1*l2))/math.pi*180
    J2 = math.asin(h/l3)/math.pi*180+angle2-90
    J3 = angle3 - (90+math.atan(c[2]/c[0])/math.pi*180)
    T1 = rotation_matrix({'u':0,'v':0,'w':J1})
    T2 = rotation_matrix({'u':0,'v':-J2,'w':0})
    T3 = rotation_matrix({'u':0,'v':-J3,'w':0})
    T0 = rotation_matrix({'u':0,'v':90,'w':0})
    T_tar = rotation_matrix(euler_tar)
    T12 = np.dot(T1, T2)
    T123 = np.dot(T12, T3)
    T123I = (np.asmatrix(T123)).I
    T0I = (np.asmatrix(T0)).I
    T456 = np.array(T123I@T_tar@T0I)

    J51 = math.acos(T456[0,0])/math.pi*180
    J52 = -math.acos(T456[0,0])/math.pi*180

    S51 = math.sin(J51/180*math.pi)
    S52 = math.sin(J52/180*math.pi)

    if(abs(T456[0,0] -1)>0.0001):
        J41 = math.atan2(-T456[1,0]/S51,T456[2,0]/S51)/math.pi*180
        J42 = math.atan2(-T456[1,0]/S52,T456[2,0]/S52)/math.pi*180
        J61 = math.atan2(-T456[0,1]/S51,-T456[0,2]/S51)/math.pi*180
        J62 = math.atan2(-T456[0,1]/S52,-T456[0,2]/S52)/math.pi*180

        JS.append([J1,J2,J3,J41,J51,J61])
        JS.append([J1,J2,J3,J42,J52,J62])

    else:
        J41 = 0
        J42 = 180
    
        if(T456[2,1] == 0):
            J61 = J41
            J62 = J42
        else:
            J61 = math.atan2(T456[2,1],T456[1,1])/math.pi*180       
            J62 = math.atan2(T456[2,1],T456[1,1])/math.pi*180 
    
        JS.append([J1,J2,J3,J41,J51,J61])
        JS.append([J1,J2,J3,J42,J52,J62])

    JS2 = []
    print(f"JS关节: {JS}")
    # config.log.logger.info(f"JS关节: {JS}")
    tolerance = 0  # 浮点精度容差
    for i in JS:
        flag = 0
        # if i[0]>=170 or i[0]<=-170:
        if i[0]>=170 or i[0]<=-170:
            config.log.logger.info(f"JS关节1: {i[0]} 超限")
            flag = 1
        if i[1]>=65+tolerance or i[1]<=-140-tolerance:
            config.log.logger.info(f"JS关节2: {i[1]} 超限")
            flag = 1
        # if i[2]>=95+tolerance or i[2]<=-80-tolerance:
        if i[2]>=110+tolerance or i[2]<=-70-tolerance:
            config.log.logger.info(f"JS关节3: {i[2]} 超限")
            flag = 1
        if i[3]>=180+tolerance or i[3]<=-180-tolerance:
            config.log.logger.info(f"JS关节4: {i[3]} 超限")
            flag = 1
        if i[4]>=114.5+tolerance or i[4]<=-114.5-tolerance:
            config.log.logger.info(f"JS关节5: {i[4]} 超限")
            flag = 1
        if i[5]>=360+tolerance or i[5]<=-360-tolerance:
            config.log.logger.info(f"JS关节6: {i[5]} 超限")
            flag = 1
        if flag == 0:
            JS2.append(i)

    if len(JS2) != 0:
        config.log.logger.info(f"JS2关节: {JS2}")
        return True,JS2
    else:
        config.log.logger.warning(f"JS失败: {JS}")
        return False,JS

def forward_solution(joints):
    """正向运动学：关节角度 -> 末端位姿（世界坐标）
    joints: [J1, J2, J3, J4, J5, J6] in degrees
    returns: (vector_tar, euler_tar)
    """
    J1, J2, J3, J4, J5, J6 = joints

    a = np.array([169.588, 0.498, 494.6])   # 基座偏移
    b = np.array([0, 0, 730.870])            # 连杆2-3
    c = np.array([826.042, 0, 99.301])       # 连杆3-4
    d2 = np.array([0, 0, 164.00])            # 工具偏移

    # 旋转矩阵
    T1 = rotation_matrix({'u':0, 'v':0, 'w':J1})
    T2 = rotation_matrix({'u':0, 'v':-J2, 'w':0})
    T3 = rotation_matrix({'u':0, 'v':-J3, 'w':0})
    T0 = rotation_matrix({'u':0, 'v':90, 'w':0})
    # T456 = Rx(J4) @ Ry(-J5) @ Rx(J6)
    T456 = np.dot(np.dot(rotation_matrix({'u':J4, 'v':0, 'w':0}),
                         rotation_matrix({'u':0, 'v':-J5, 'w':0})),
                  rotation_matrix({'u':J6, 'v':0, 'w':0}))

    # 末端姿态 T_tar = T1 @ T2 @ T3 @ T456 @ T0
    T_tar = np.dot(np.dot(np.dot(np.dot(T1, T2), T3), T456), T0)

    # 提取欧拉角 (rotation_matrix = Rz(w) @ Ry(v) @ Rx(u))
    u = math.atan2(T_tar[2,1], T_tar[2,2]) / math.pi * 180
    v = math.atan2(-T_tar[2,0], math.sqrt(T_tar[2,1]**2 + T_tar[2,2]**2)) / math.pi * 180
    w = math.atan2(T_tar[1,0], T_tar[0,0]) / math.pi * 180
    euler_tar = {'u':u, 'v':v, 'w':w}

    # 位置计算：腕部中心 = 基座偏移 + 连杆b + 连杆c
    P1 = revolve({'u':0, 'v':0, 'w':J1}, a)
    b_rot = revolve({'u':0, 'v':0, 'w':J1}, revolve({'u':0, 'v':-J2, 'w':0}, b))
    c_rot = revolve({'u':0, 'v':0, 'w':J1}, revolve({'u':0, 'v':-J2, 'w':0}, revolve({'u':0, 'v':-J3, 'w':0}, c)))
    P2 = P1 + b_rot + c_rot  # 腕部中心

    # 末端位置 = 腕部中心 + 工具偏移
    vector_tar = P2 + revolve(euler_tar, d2)

    return vector_tar, euler_tar

def get_dynamic_transition_poss0(default_poss0, max_diff=200):
    """动态生成过渡关节位置poss[0]
    将default_poss0（关节坐标）转换为世界坐标，与当前机械臂x比较
    如果x轴差距超过max_diff，生成中间过渡点并转换为关节坐标
    否则使用默认的固定关节位置
    """
    try:
        # 从default_poss0提取关节角度
        joints = [
            default_poss0['x'] / 1000.0,
            default_poss0['y'] / 1000.0,
            default_poss0['z'] / 1000.0,
            default_poss0['u'] / 1000.0,
            default_poss0['v'] / 1000.0,
            default_poss0['w'] / 1000.0
        ]

        # 正向运动学：关节角度 -> 世界坐标
        target_vector, target_euler = forward_solution(joints)

        current_x = config.currentPos['x']
        target_x = target_vector[0]
        x_diff = abs(current_x - target_x)

        if x_diff > max_diff:
            # x差距过大，生成中间过渡点
            if current_x > target_x:
                mid_x = current_x - max_diff
            else:
                mid_x = current_x + max_diff

            mid_vector = np.array([mid_x, target_vector[1], target_vector[2]])
            success, js = inverse_solution(target_euler, mid_vector)
            if success and len(js) > 0:
                joint = js[0]
                config.log.logger.info(f"动态过渡点: 当前x={current_x:.1f}, 目标x={target_x:.1f}, 中间x={mid_x:.1f}")
                return {
                    'x': int(joint[0]*1000),
                    'y': int(joint[1]*1000),
                    'z': int(joint[2]*1000),
                    'u': int(joint[3]*1000),
                    'v': int(joint[4]*1000),
                    'w': int(joint[5]*1000)
                }
            else:
                config.log.logger.warning(f"动态过渡点逆解失败, 使用默认位置: x_diff={x_diff:.1f}")
        else:
            # x轴差距未超过max_diff，无需生成过渡点，记录当前x和目标x
            config.log.logger.info(f"动态过渡点: 当前x={current_x:.1f}, 目标x={target_x:.1f}, x差={x_diff:.1f}未超{max_diff}mm, 使用默认位置")
    except Exception as e:
        config.log.logger.warning(f"get_dynamic_transition_poss0异常: {e}")

    # 使用默认的固定关节位置
    return default_poss0

def CheckLimit(EndPos, action_name=""):
    # 如果配置中关闭了限位检查，直接返回True
    if config.CHECK_LIMIT == 0:
        return True

    euler_tar = {'u':EndPos['u'] / 1000,'v':EndPos['v'] / 1000,'w':EndPos['w'] / 1000}
    vector_tar = np.array([EndPos['x'] / 1000,EndPos['y'] / 1000,EndPos['z'] / 1000])
    result = inverse_solution(euler_tar,vector_tar)
    if result[0] == True:
        print("目标位置正常")
        return True
    else:
        error_info = f" 限位报警: {action_name} 目标位置超限"
        error_info += f"\n  目标位姿: x={vector_tar[0]}, y={vector_tar[1]}, z={vector_tar[2]}, u={euler_tar['u']}, v={euler_tar['v']}, w={euler_tar['w']}"
        error_info += f"\n  逆解结果: {result[1]}"
        config.log.logger.warning(error_info)
        print(error_info)
        return False

# ==================== 限位预测与回退 ====================

# 关节限位范围
JOINT_LIMITS = {
    1: (-170, 170),
    2: (-140, 65),
    3: (-70, 110),
    4: (-180, 180),
    5: (-114.5, 114.5),
    6: (-360, 360),
}

def CheckPoseValid(x, y, z, u, v, w):
    """快速检查一个位姿（单位：米/度）是否在关节限位内"""
    euler_tar = {'u': u, 'v': v, 'w': w}
    vector_tar = np.array([x, y, z])
    result = inverse_solution(euler_tar, vector_tar)
    return result[0]

def GetOverLimitJoints(x, y, z, u, v, w):
    """返回超限的关节编号列表"""
    euler_tar = {'u': u, 'v': v, 'w': w}
    vector_tar = np.array([x, y, z])
    result = inverse_solution(euler_tar, vector_tar)
    if result[0]:
        return []
    
    over_joints = []
    for js in result[1]:
        j_vals = js
        for j_idx, (jmin, jmax) in JOINT_LIMITS.items():
            if j_vals[j_idx - 1] >= jmax or j_vals[j_idx - 1] <= jmin:
                if j_idx not in over_joints:
                    over_joints.append(j_idx)
    return over_joints

def FindSafeAxisValue(axis, fixed_vals, euler, current_val, search_range=200, precision=0.5):
    """
    保持其他 5 个分量不变，在 current_val ± search_range 内二分查找 axis 的安全值。
    优先往减小方向搜，不行再往增大方向搜。
    
    axis: 'x', 'y', 'z' — 要调整的轴
    fixed_vals: dict — 其他轴的值 {'x':..., 'y':..., 'z':...}（不含当前轴）
    euler: dict — {'u':..., 'v':..., 'w':...}
    current_val: float — 当前轴的值（毫米）
    search_range: float — 搜索范围（毫米），默认 ±200mm
    precision: float — 二分精度（毫米），默认 0.5mm
    
    返回: (found, safe_val)
    """
    x = fixed_vals.get('x', 0)
    y = fixed_vals.get('y', 0)
    z = fixed_vals.get('z', 0)
    u, v, w = euler['u'], euler['v'], euler['w']

    def is_valid(val):
        if axis == 'x':
            return CheckPoseValid(val, y, z, u, v, w)
        elif axis == 'y':
            return CheckPoseValid(x, val, z, u, v, w)
        elif axis == 'z':
            return CheckPoseValid(x, y, val, u, v, w)
        return False

    # 如果当前值已有效，直接返回
    if is_valid(current_val):
        return True, current_val

    def binary_search(valid_val, invalid_val):
        """
        二分法找valid_val和invalid_val之间的安全临界值。
        valid_val 必须是有效的（不限位），invalid_val 必须是无效的（限位）。
        返回的是最靠近 invalid_val 的那个安全值。
        """
        if valid_val < invalid_val:
            # 有效值较小，往增大方向搜，返回最大的有效值
            low, high = valid_val, invalid_val
            for _ in range(50):
                mid = (low + high) / 2
                if is_valid(mid):
                    low = mid
                else:
                    high = mid
                if high - low < precision:
                    return low
            return low
        else:
            # 有效值较大，往减小方向搜，返回最小的有效值
            low, high = invalid_val, valid_val
            for _ in range(50):
                mid = (low + high) / 2
                if is_valid(mid):
                    high = mid
                else:
                    low = mid
                if high - low < precision:
                    return high
            return high

    # 1. 优先往减小方向搜（x更小的方向）
    step_mm = 100  # 粗搜步长 100mm
    low_end = current_val - search_range
    low = current_val
    
    for _ in range(int(search_range / step_mm) + 1):
        low -= step_mm
        if low < low_end:
            break
        if is_valid(low):
            # low有效，current_val无效，有效值较小 → valid_val < invalid_val
            return True, binary_search(low, current_val)

    # 2. 减小方向无效，尝试增大方向（x更大的方向）
    high_end = current_val + search_range
    high = current_val
    
    for _ in range(int(search_range / step_mm) + 1):
        high += step_mm
        if high > high_end:
            break
        if is_valid(high):
            # high有效，current_val无效，有效值较大 → valid_val > invalid_val
            return True, binary_search(high, current_val)

    config.log.logger.warning(f"FindSafeAxisValue: {axis}轴在 {current_val:.1f}mm ±{search_range}mm 内全无效")
    return False, None


def AdjustPosByLimit(EndPos, action_name="", adjust_axis='x'):
    """
    对超限位姿，在指定的 adjust_axis 轴 ±200mm 内查找安全值。
    必须指定 adjust_axis，不会自动切换其他轴。
    
    adjust_axis: 'x', 'y', 'z' — 只调整这一个轴
    
    返回: (adjusted, new_EndPos_dict) — adjusted=False 时 new_EndPos_dict 为原始值
    """
    if config.CHECK_LIMIT == 0:
        return True, EndPos

    if CheckLimit(EndPos, action_name):
        return True, EndPos

    # 单位转换
    x = EndPos['x'] / 1000.0
    y = EndPos['y'] / 1000.0
    z = EndPos['z'] / 1000.0
    u = EndPos['u'] / 1000.0
    v = EndPos['v'] / 1000.0
    w = EndPos['w'] / 1000.0

    fixed_vals = {'x': x, 'y': y, 'z': z}
    cur_val = fixed_vals.pop(adjust_axis)

    found, safe_val = FindSafeAxisValue(adjust_axis, fixed_vals, {'u': u, 'v': v, 'w': w}, cur_val)

    if found and safe_val is not None and abs(safe_val - cur_val) > 0.0005:
        new_pos = dict(EndPos)
        new_pos[adjust_axis] = int(safe_val * 1000)

        info = f"限位回退: {action_name} {adjust_axis}轴 {EndPos[adjust_axis]/1000:.1f}mm → {safe_val:.1f}mm"
        config.log.logger.info(info)
        print(info)

        if CheckLimit(new_pos, action_name):
            return True, new_pos

    error_info = f"限位回退失败: {action_name} {adjust_axis}轴在 {EndPos[adjust_axis]/1000:.0f}mm ±200mm 内无法找到安全值"
    config.log.logger.warning(error_info)
    print(error_info)
    return False, EndPos

# ==================== 限位预测与回退 END ====================

def route_planning3(startPos,EndPos,hight):

    poss = []

    vector_start = np.array([startPos['x'],startPos['y'],startPos['z']])
    euler_start = {'u':startPos['u'],'v':startPos['v'],'w':startPos['w']}
    vector_end = np.array([EndPos['x'],EndPos['y'],EndPos['z']])
    euler_end = {'u':EndPos['u'],'v':EndPos['v'],'w':EndPos['w']}
    t_start = revolve(euler_start,np.array([0,0,100]))
    t_end = revolve(euler_end,np.array([0,0,100]))
    w_start = math.atan2(t_start[1],t_start[0])/math.pi*180
    w_end = math.atan2(t_end[1],t_end[0])/math.pi*180
    w_point_start = math.atan2(startPos['y'],startPos['x'])/math.pi*180
    w_point_end = math.atan2(EndPos['y'],EndPos['x'])/math.pi*180
    r_start = (startPos['x']**2+startPos['y']**2)**0.5
    r_end = (EndPos['x']**2+EndPos['y']**2)**0.5

    #point = copy.deepcopy(startPos)
    #point['z'] = hight
    #poss.append(point)

    for i in range(0,4):
        point = {'x':0,'y':0,'z':0,'u':0,'v':90,'w':0} 
        w_point = w_point_start + (w_point_end - w_point_start)/4*(i)
        r = r_start +(r_end -r_start)/4*(i)
        point['x'] = r*math.cos(w_point/180*math.pi)
        point['y'] = r*math.sin(w_point/180*math.pi)
        point['z'] = hight
        point['w'] = w_start + (w_end - w_start)/4*(i)
        if point['x'] < 650 and hight > 1100:
            hight = 1100
        poss.append(point)
        
    point = copy.deepcopy(EndPos)
    point['z'] = hight
    poss.append(point)
    poss_arm = []
    for i in poss:
        poss_arm.append({'x':int(i['x']*1000),'y':int(i['y']*1000),'z':int(i['z']*1000),'u':int(i['u']*1000),'v':int(i['v']*1000),'w':int(i['w']*1000)})
        print(i)
    
    for j in poss_arm:
        if not CheckLimit(j, "route_planning3"):
            config.log.logger.warning(f"目标位置 {j} 超限route_planning3")
    
    return poss,poss_arm

def route_planning3_cw(startPos,EndPos,hight,lower_x=450,n_points=4):
    """
    顺时针旋转路径规划（w角度递减方向）。
    适用场景：放置到左托盘(R07等)，w需要从90→0→-90方向递减旋转。
    """
    poss = []

    vector_start = np.array([startPos['x'],startPos['y'],startPos['z']])
    euler_start = {'u':startPos['u'],'v':startPos['v'],'w':startPos['w']}
    vector_end = np.array([EndPos['x'],EndPos['y'],EndPos['z']])
    euler_end = {'u':EndPos['u'],'v':EndPos['v'],'w':EndPos['w']}
    t_start = revolve(euler_start,np.array([0,0,100]))
    t_end = revolve(euler_end,np.array([0,0,100]))
    w_start = math.atan2(t_start[1],t_start[0])/math.pi*180
    w_end = math.atan2(t_end[1],t_end[0])/math.pi*180
    # 归一化到 [0, 360)
    # w_start = w_start % 360
    # w_end = w_end % 360
    # # 强制顺时针（递减）：如果目标角度大于起始角度，减360使其递减
    # if w_end > w_start:

    # 强制顺时针（递减）：若目标角度大于起始，减360使其递减
    w_diff = w_end - w_start
    if w_diff > 0:
        w_end -= 360
    w_point_start = math.atan2(startPos['y'],startPos['x'])/math.pi*180
    w_point_end = math.atan2(EndPos['y'],EndPos['x'])/math.pi*180
    r_start = (startPos['x']**2+startPos['y']**2)**0.5
    r_end = (EndPos['x']**2+EndPos['y']**2)**0.5

    #point = copy.deepcopy(startPos)
    #point['z'] = hight
    #poss.append(point)
    
    for i in range(0,n_points):
        point = {'x':0,'y':0,'z':0,'u':0,'v':90,'w':0} 
        w_point = w_point_start + (w_point_end - w_point_start)/n_points*(i)
        r = r_start +(r_end -r_start)/n_points*(i)
        point['x'] = r*math.cos(w_point/180*math.pi)
        point['y'] = r*math.sin(w_point/180*math.pi)
        if point['x'] < lower_x and hight > 1100:
            point['z'] = 1000
        else:
            point['z'] = hight
        point['w'] = w_start + (w_end - w_start)/n_points*(i)
        poss.append(point)
        
    point = copy.deepcopy(EndPos)
    if point['x'] < lower_x and hight > 1100:
        point['z'] = 1000
    else:
        point['z'] = hight
    poss.append(point)
    poss_arm = []
    for i in poss:
        poss_arm.append({'x':int(i['x']*1000),'y':int(i['y']*1000),'z':int(i['z']*1000),'u':int(i['u']*1000),'v':int(i['v']*1000),'w':int(i['w']*1000)})
        print(i)
    
    for j in poss_arm:
        if not CheckLimit(j, "route_planning3_cw"):
            config.log.logger.warning(f"目标位置 {j} 超限route_planning3_cw")
    
    return poss,poss_arm


def route_planning3_ccw(startPos,EndPos,hight,lower_x=450,n_points=4):
    """
    逆时针旋转路径规划（w角度递增方向）。
    适用场景：放置到右托盘(R13等)，w需要从90→180→270(-90)方向递增旋转。
    """
    poss = []

    vector_start = np.array([startPos['x'],startPos['y'],startPos['z']])
    euler_start = {'u':startPos['u'],'v':startPos['v'],'w':startPos['w']}
    vector_end = np.array([EndPos['x'],EndPos['y'],EndPos['z']])
    euler_end = {'u':EndPos['u'],'v':EndPos['v'],'w':EndPos['w']}
    t_start = revolve(euler_start,np.array([0,0,100]))
    t_end = revolve(euler_end,np.array([0,0,100]))
    w_start = math.atan2(t_start[1],t_start[0])/math.pi*180
    w_end = math.atan2(t_end[1],t_end[0])/math.pi*180
    # 归一化到 [0, 360)
    # w_start = w_start % 360
    # w_end = w_end % 360
    # # 强制逆时针（递增）：如果目标角度小于起始角度，加360使其递增
    # if w_end < w_start:

    # 强制逆时针（递增）：若目标角度小于起始，加360使其递增
    w_diff = w_end - w_start
    if w_diff < 0:
        w_end += 360
    w_point_start = math.atan2(startPos['y'],startPos['x'])/math.pi*180
    w_point_end = math.atan2(EndPos['y'],EndPos['x'])/math.pi*180
    r_start = (startPos['x']**2+startPos['y']**2)**0.5
    r_end = (EndPos['x']**2+EndPos['y']**2)**0.5

    #point = copy.deepcopy(startPos)
    #point['z'] = hight
    #poss.append(point)

    for i in range(0,n_points):
        point = {'x':0,'y':0,'z':0,'u':0,'v':90,'w':0} 
        w_point = w_point_start + (w_point_end - w_point_start)/n_points*(i)
        r = r_start +(r_end -r_start)/n_points*(i)
        point['x'] = r*math.cos(w_point/180*math.pi)
        point['y'] = r*math.sin(w_point/180*math.pi)
        if point['x'] < lower_x and hight > 1100:
            point['z'] = 1000
        else:
            point['z'] = hight
        point['w'] = w_start + (w_end - w_start)/n_points*(i)
        poss.append(point)
        
    point = copy.deepcopy(EndPos)
    if point['x'] < lower_x and hight > 1100:
        point['z'] = 1000
    else:
        point['z'] = hight
    poss.append(point)
    poss_arm = []
    for i in poss:
        poss_arm.append({'x':int(i['x']*1000),'y':int(i['y']*1000),'z':int(i['z']*1000),'u':int(i['u']*1000),'v':int(i['v']*1000),'w':int(i['w']*1000)})
        print(i)
    
    for j in poss_arm:
        if not CheckLimit(j, "route_planning3_ccw"):
            config.log.logger.warning(f"目标位置 {j} 超限route_planning3_ccw")
    
    return poss,poss_arm

def route_planning3_auto(startPos,EndPos,hight,preferred='cw',lower_x=None,n_points=4):
    """
    自适应旋转路径规划：优先按指定方向，若中间点超限则自动回退到反向。
    preferred: 'cw' 顺时针优先(R07等), 'ccw' 逆时针优先(R13等)
    """
    # 首选方向
    cw_lower = 450 if lower_x is None else lower_x
    ccw_lower = 450 if lower_x is None else lower_x
    if preferred == 'cw':
        poss, poss_arm = route_planning3_cw(startPos, EndPos, hight, cw_lower, n_points)
    else:
        poss, poss_arm = route_planning3_ccw(startPos, EndPos, hight, ccw_lower, n_points)
    
    # 检查中间点是否超限
    all_ok = True
    for j in poss_arm:
        if not CheckLimit(j, "route_planning3_auto"):
            all_ok = False
            break
    
    if not all_ok:
        config.log.logger.info(f"首选方向({preferred})超限，自动回退到反向")
        if preferred == 'cw':
            poss, poss_arm = route_planning3_ccw(startPos, EndPos, hight, ccw_lower, n_points)
        else:
            poss, poss_arm = route_planning3_cw(startPos, EndPos, hight, cw_lower, n_points)
        
        for j in poss_arm:
            if not CheckLimit(j, "route_planning3_auto"):
                config.log.logger.warning(f"目标位置 {j} 超限(双向均超限route_planning3_auto)")
    
    return poss, poss_arm

def route_planning4(startPos,EndPos,hight):

    poss = []

    vector_start = np.array([startPos['x'],startPos['y'],startPos['z']])
    euler_start = {'u':startPos['u'],'v':startPos['v'],'w':startPos['w']}
    vector_end = np.array([EndPos['x'],EndPos['y'],EndPos['z']])
    euler_end = {'u':EndPos['u'],'v':EndPos['v'],'w':EndPos['w']}
    t_start = revolve(euler_start,np.array([0,0,100]))
    t_end = revolve(euler_end,np.array([0,0,100]))
    w_start = math.atan2(t_start[1],t_start[0])/math.pi*180
    w_end = math.atan2(t_end[1],t_end[0])/math.pi*180
    # 角度最短路径修正：确保 |w_end - w_start| <= 180，且中间值不超出 [0, 360)
    w_diff = w_end - w_start
    if w_diff > 180:
        w_end_test = w_end - 360
        if w_end_test >= 0:  # 最短路径不会产生负角度，可以走捷径
            w_end = w_end_test
    elif w_diff < -180:
        w_end_test = w_end + 360
        if w_end_test <= 360:  # 最短路径不会超出360，可以走捷径
            w_end = w_end_test
    w_point_start = math.atan2(startPos['y'],startPos['x'])/math.pi*180
    w_point_end = math.atan2(EndPos['y'],EndPos['x'])/math.pi*180
    r_start = (startPos['x']**2+startPos['y']**2)**0.5
    r_end = (EndPos['x']**2+EndPos['y']**2)**0.5

    #point = copy.deepcopy(startPos)
    #point['z'] = hight
    #poss.append(point)

    for i in range(0,4):
        point = {'x':0,'y':0,'z':0,'u':0,'v':90,'w':0} 
        w_point = w_point_start + (w_point_end - w_point_start)/4*(i)
        r = r_start +(r_end -r_start)/4*(i)
        point['x'] = r*math.cos(w_point/180*math.pi)
        point['y'] = r*math.sin(w_point/180*math.pi)
        point['z'] = hight
        point['w'] = w_start + (w_end - w_start)/4*(i)
        if point['x'] < 650 and hight > 1100:
            hight = 1100
        poss.append(point)
        
    point = copy.deepcopy(EndPos)
    point['z'] = hight
    poss.append(point)
    poss_arm = []
    for i in poss:
        poss_arm.append({'x':int(i['x']*1000),'y':int(i['y']*1000),'z':int(i['z']*1000),'u':int(i['u']*1000),'v':int(i['v']*1000),'w':int(i['w']*1000)})
        print(i)
    
    for j in poss_arm:
        if not CheckLimit(j, "route_planning4"):
            config.log.logger.warning(f"目标位置 {j} 超限route_planning4")
    
    return poss,poss_arm
    

def route_planning_cw(startPos,EndPos,hight):
    """顺时针(w递减)，6个中间点"""
    poss = []

    vector_start = np.array([startPos['x'],startPos['y'],startPos['z']])
    euler_start = {'u':startPos['u'],'v':startPos['v'],'w':startPos['w']}
    vector_end = np.array([EndPos['x'],EndPos['y'],EndPos['z']])
    euler_end = {'u':EndPos['u'],'v':EndPos['v'],'w':EndPos['w']}
    t_start = revolve(euler_start,np.array([0,0,100]))
    t_end = revolve(euler_end,np.array([0,0,100]))
    w_start = math.atan2(t_start[1],t_start[0])/math.pi*180
    w_end = math.atan2(t_end[1],t_end[0])/math.pi*180
    # 强制顺时针（递减）：若 w_end > w_start，减360使其递减
    if w_end > w_start:
        w_end -= 360
    w_point_start = math.atan2(startPos['y'],startPos['x'])/math.pi*180
    w_point_end = math.atan2(EndPos['y'],EndPos['x'])/math.pi*180
    r_start = (startPos['x']**2+startPos['y']**2)**0.5
    r_end = (EndPos['x']**2+EndPos['y']**2)**0.5

    for i in range(0,6):
        point = {'x':0,'y':0,'z':0,'u':0,'v':90,'w':0} 
        w_point = w_point_start + (w_point_end - w_point_start)/6*(i)
        r = r_start +(r_end -r_start)/6*(i)
        point['x'] = r*math.cos(w_point/180*math.pi)
        point['y'] = r*math.sin(w_point/180*math.pi)
        point['z'] = hight
        point['w'] = w_start + (w_end - w_start)/6*(i)
        poss.append(point)
        
    point = copy.deepcopy(EndPos)
    point['z'] = hight
    poss.append(point)
    poss_arm = []
    for i in poss:
        poss_arm.append({'x':int(i['x']*1000),'y':int(i['y']*1000),'z':int(i['z']*1000),'u':int(i['u']*1000),'v':int(i['v']*1000),'w':int(i['w']*1000)})
        print(i)
    
    return poss,poss_arm


def route_planning_ccw(startPos,EndPos,hight):
    """逆时针(w递增)，6个中间点"""
    poss = []

    vector_start = np.array([startPos['x'],startPos['y'],startPos['z']])
    euler_start = {'u':startPos['u'],'v':startPos['v'],'w':startPos['w']}
    vector_end = np.array([EndPos['x'],EndPos['y'],EndPos['z']])
    euler_end = {'u':EndPos['u'],'v':EndPos['v'],'w':EndPos['w']}
    t_start = revolve(euler_start,np.array([0,0,100]))
    t_end = revolve(euler_end,np.array([0,0,100]))
    w_start = math.atan2(t_start[1],t_start[0])/math.pi*180
    w_end = math.atan2(t_end[1],t_end[0])/math.pi*180
    # 强制逆时针（递增）：若 w_end < w_start，加360使其递增
    if w_end < w_start:
        w_end += 360
    w_point_start = math.atan2(startPos['y'],startPos['x'])/math.pi*180
    w_point_end = math.atan2(EndPos['y'],EndPos['x'])/math.pi*180
    r_start = (startPos['x']**2+startPos['y']**2)**0.5
    r_end = (EndPos['x']**2+EndPos['y']**2)**0.5

    for i in range(0,6):
        point = {'x':0,'y':0,'z':0,'u':0,'v':90,'w':0} 
        w_point = w_point_start + (w_point_end - w_point_start)/6*(i)
        r = r_start +(r_end -r_start)/6*(i)
        point['x'] = r*math.cos(w_point/180*math.pi)
        point['y'] = r*math.sin(w_point/180*math.pi)
        point['z'] = hight
        point['w'] = w_start + (w_end - w_start)/6*(i)
        poss.append(point)
        
    point = copy.deepcopy(EndPos)
    point['z'] = hight
    poss.append(point)
    poss_arm = []
    for i in poss:
        poss_arm.append({'x':int(i['x']*1000),'y':int(i['y']*1000),'z':int(i['z']*1000),'u':int(i['u']*1000),'v':int(i['v']*1000),'w':int(i['w']*1000)})
        print(i)
    
    return poss,poss_arm


def route_planning(startPos,EndPos,hight):
    """
    自适应旋转路径规划(6中间点)：优先CW(递减)，若中间点超限自动回退CCW(递增)。
    """
    # 首选顺时针
    poss, poss_arm = route_planning_cw(startPos, EndPos, hight)
    
    # 检查中间点是否超限
    all_ok = True
    for j in poss_arm:
        if not CheckLimit(j, "route_planning_auto"):
            all_ok = False
            break
    
    if not all_ok:
        config.log.logger.info("CW路径超限，自动回退CCW")
        poss, poss_arm = route_planning_ccw(startPos, EndPos, hight)
        
        for j in poss_arm:
            if not CheckLimit(j, "route_planning_auto"):
                config.log.logger.warning(f"目标位置 {j} 超限(双向均超限route_planning)")
    
    return poss, poss_arm


#视觉自检，自标定
def StarStartUpPreparation():
    action = 0
    ##1.013538046,0.014249271,0.021339918,   -0.012247965,1.017577204,-0.008829735,    -0.014586829,0.016555877,1.021206479,
    vectorA = config.vectorA
    #440.5351145	31.38990992	85.48878011

    # vector1 = np.array([-132.465,  -37.636,  463.242])#相机偏移 旧标定
    #gui6.2
    vector1 = np.array([-84.233,  33.591,  455.752])#相机偏移 2026-10-07
    # 旧值: np.array([-135.503,  37.12,  474.793])
    current_time = datetime.now()
    while True: 
        current_time = datetime.now()
        if action == 0:
            if getStep() == False:
                config.setLinks.linkstar()
                action = 1
        if action == 1:
            if getStep() == False:                
                vectorStart = np.array([config.currentPos['x'],config.currentPos['y'],config.currentPos['z']])
                eulerStart = { 'u':config.currentPos['u'], 'v':config.currentPos['v'], 'w':config.currentPos['w'] }
                config.database.insert(str(current_time),0,vectorStart[0],vectorStart[1],vectorStart[2],eulerStart['u'],eulerStart['v'],eulerStart['w'])
                hight = 1100
                startPos = copy.deepcopy(config.currentPos)
                EndPos = {'x':583,'y':1101,'z':hight,'u':0,'v':90,'w':0}               
                trans,poss_arm = route_planning(startPos,EndPos,hight)
                # 超限检测：任一路径点超限则中止回到初始点，并进入任务失败(1001)
                if not all(CheckLimit(p, "StarStartUpPreparation") for p in poss_arm):
                    config.log.logger.error("回初始点路径超限，中止返回起点，任务失败")
                    config.links = []
                    config.action = 1001
                    break
                poss = copy.deepcopy(poss_arm)
                count = len(poss_arm)
                for i in range(0,8-count):
                    poss.append(poss_arm[len(poss_arm)-1])
                config.links = config.setLinks.links_action22(poss)#回到初始点 

                action = 2
        if action == 2:
            if getStep() == False:                
                poss = [] 
                vectorVisBarcode = np.array([583,1101,135])  # 抬高80mm：55→135
                eulerVisBarcode = { 'u':0, 'v':90, 'w':0 }
                poss.append({'x':int(69.141*1000),'y':int(-16.940*1000),'z':int(-6.950*1000),'u':int(81.228*1000),'v':int(70.999*1000),'w':int(-64.640*1000)})
                poss.append({'x':int(vectorVisBarcode[0]*1000),'y':int(vectorVisBarcode[1]*1000),'z':int(vectorVisBarcode[2]*1000),'u':int(eulerVisBarcode['u']*1000),'v':int(eulerVisBarcode['v']*1000),'w':int(eulerVisBarcode['w']*1000)})
                config.setLinks.links_action18(poss,175,50)#识别二维码
                action = 3
        if action == 3:
            if getStep() == False:
                recvVisBarcode = revolve(eulerVisBarcode,vectorA@(VIS_COORD_TO_RAW@np.array([config.POS_barcode['x'],config.POS_barcode['y'],config.POS_barcode['z']])))
                vector1_2 =  revolve(eulerVisBarcode,vector1)
                vectorPosBarcode = vectorVisBarcode + vector1_2+recvVisBarcode
                
                # 相机参数对比日志
                config.log.logger.info(f"视觉自检-相机参数对比:")
                config.log.logger.info(f"  相机偏移: {vector1}")
                config.log.logger.info(f"  识别点: {vectorVisBarcode}")
                config.log.logger.info(f"  POS_barcode原始: [{config.POS_barcode['x']},{config.POS_barcode['y']},{config.POS_barcode['z']}]")
                config.log.logger.info(f"  recvVisBarcode计算值: {recvVisBarcode}")
                config.log.logger.info(f"  vectorPosBarcode最终: {vectorPosBarcode}")
                
                config.database.insert(str(current_time),600,config.POS_barcode['x'],config.POS_barcode['y'],config.POS_barcode['z'],vectorPosBarcode[0],vectorPosBarcode[1],vectorPosBarcode[2])
                poss = []
                vectorStart = np.array([config.currentPos['x'],config.currentPos['y'],config.currentPos['z']])
                eulerStart = { 'u':config.currentPos['u'], 'v':config.currentPos['v'], 'w':config.currentPos['w'] }
                #config.database.insert(str(current_time),0,vectorStart[0],vectorStart[1],vectorStart[2],eulerStart['u'],eulerStart['v'],eulerStart['w'])
                hight = 1000
                startPos = copy.deepcopy(config.currentPos)
                EndPos = {'x':900,'y':0,'z':hight,'u':0,'v':90,'w':0}               
                trans,poss_arm = route_planning(startPos,EndPos,hight)
                poss = copy.deepcopy(poss_arm)
                count = len(poss_arm)
                for i in range(0,8-count):
                    poss.append(poss_arm[len(poss_arm)-1])
                #config.setLinks.links_action22(poss)#回到拆箱取纱起点
                action = 4
                           
                
        if action == 4:
            if getStep() == False:
                pos_mren = []
                pos_mren.append(np.array([600,725,95]))
                pos_mren.append(np.array([350,725,95]))
                pos_mren.append(np.array([100,725,95]))
                pos_mren.append(np.array([-150,725,95]))
                pos_mren.append(np.array([-400,725,95]))
                pos_mren.append(np.array([-650,725,95]))

                pos_mren.append(np.array([600,975,95]))
                pos_mren.append(np.array([350,975,95]))
                pos_mren.append(np.array([100,975,95]))
                pos_mren.append(np.array([-150,975,95]))
                pos_mren.append(np.array([-400,975,95]))
                pos_mren.append(np.array([-650,975,95]))

                pos_mren.append(np.array([600,1225,95]))
                pos_mren.append(np.array([350,1225,95]))
                pos_mren.append(np.array([100,1225,95]))
                pos_mren.append(np.array([-150,1225,95]))
                pos_mren.append(np.array([-400,1225,95]))
                pos_mren.append(np.array([-650,1225,95]))

                pos_mren.append(np.array([600,1475,95]))
                pos_mren.append(np.array([350,1475,95]))
                pos_mren.append(np.array([100,1475,95]))
                pos_mren.append(np.array([-150,1475,95]))
                pos_mren.append(np.array([-400,1475,95]))
                pos_mren.append(np.array([-650,1475,95]))

                pos_mren.append(np.array([600,-725,103]))
                pos_mren.append(np.array([350,-725,103]))
                pos_mren.append(np.array([100,-725,103]))
                pos_mren.append(np.array([-150,-725,103]))
                pos_mren.append(np.array([-400,-725,103]))
                #pos_mren.append(np.array([-650,-725,95]))

                pos_mren.append(np.array([600,-975,103]))
                pos_mren.append(np.array([350,-975,103]))
                pos_mren.append(np.array([100,-975,103]))
                pos_mren.append(np.array([-150,-975,103]))
                pos_mren.append(np.array([-400,-975,103]))
                #pos_mren.append(np.array([-650,-975,95]))

                pos_mren.append(np.array([600,-1225,103]))
                pos_mren.append(np.array([350,-1225,103]))
                pos_mren.append(np.array([100,-1225,103]))
                pos_mren.append(np.array([-150,-1225,103]))
                pos_mren.append(np.array([-400,-1225,103]))
                #pos_mren.append(np.array([-650,-1225,95]))

                pos_mren.append(np.array([600,-1475,103]))
                pos_mren.append(np.array([350,-1475,103]))
                pos_mren.append(np.array([100,-1475,103]))
                pos_mren.append(np.array([-150,-1475,103]))
                pos_mren.append(np.array([-400,-1475,103]))
                #pos_mren.append(np.array([-650,-1475,95]))


                return pos_mren


def MatchCartonByMaterial(materialID):
    material_mapping = {
        "11010222": 26,   # 百宏 09R8883D
        "11020065": 27,   # 百宏 85F4616
        "11010186": 28,   # 鑫森 GDF76H505
        "11010225": 24,   # 嘉华 AS40341-ZXK
        "11010103": 25,   # 盛虹 S095/M030
        "1": 30,   
        "GDF45001S": 31,  #在回收小版纱锭  GDF45001S
        "DF43503Z": 32,   # 鑫森 44dtex/36f  DF43503Z
    }
    if materialID in material_mapping:
        return material_mapping[materialID]
    else:
        config.log.logger.info(f"未找到物料ID {materialID} 的映射，使用默认值 carton_numder=1")
        return 1


# """
# ident_point 识别点
# visual_coordinate 视觉坐标
# ident_euler 识别姿态
# camera_T 相机偏移矩阵
# 函数名：获取物体的实际位置
# """
# def GetRealPoint(ident_point,visual_coordinate,ident_euler,camera_T):#获取物体的实际位置
#     vectorA = config.vectorA
#     camera_T_R = revolve(ident_euler,camera_T)
#     visual_coordinate_R = revolve({ 'u':0, 'v':0, 'w':ident_euler['w']},vectorA@visual_coordinate)   
#     real_point = ident_point + camera_T_R + visual_coordinate_R 
#     return copy.deepcopy(real_point)


# """
# real_point 物体的实际位置
# clamp_euler 夹爪夹取姿态
# clamp_T 夹爪偏移矩阵
# 函数名：获取夹取点
# """
# def GetThePinchPoint(real_point,clamp_euler,clamp_T):#获取夹取点
#     clamp_T_R = revolve(clamp_euler,clamp_T)    
#     clamp_point = real_point - clamp_T_R
#     return copy.deepcopy(clamp_point)

# """
# real_point 物体的实际点位
# camera_T 相机偏移
# ident_euler 二次识别时的姿态
# hight 再次识别物体，相机与物体的高度
# 函数名：获取再次识别点
# """
# def GetTwiceIdentPoint(real_point,camera_T,ident_euler,hight):#获取二次识别点位
#     vectorA = config.vectorA#旋转矩阵
#     vector_target = revolve({ 'u':0, 'v':0, 'w':ident_euler['w'] },vectorA@np.array([0,0,-hight]))
#     camera_T_R = revolve(ident_euler,camera_T)
#     twice_ident_point = real_point - vector_target - camera_T_R    
#     return copy.deepcopy(twice_ident_point)


# Management 侧视觉坐标约定: x/y 互换 + 三轴取负(M)。
# GetRealPoint 收到的 visual_coordinate 是该约定下的值，需先还原为相机原始坐标，再乘标定矩阵。
VIS_COORD_TO_RAW = np.array([[0,-1,0],[-1,0,0],[0,0,-1]])

# ===== 相机标定: 按机械臂 w 姿态分档 =====
# 相机偏移与旋转矩阵在"相机相对法兰"下本应是常量, 但实测发现随 w 姿态有系统性差异,
# 故按 w 分别标定三组锚点, 使用时按 ident_euler['w'] 与锚点的角距离就近选取(不做插值)。
# 只有用标准相机偏移(vector1)的调用点才走分档; 显式传了别的偏移(如托盘识别的 vector11/
# vector22_2)或 euler 的 w 不属于 ±90/0 附近时, 调用方传 use_w_calib=False 回退单一组。
USE_W_BASED_CALIB = True
CAM_CALIB = [
    {'w': 90, 'T': np.array([-84.233, 33.591, 455.752]),
     'A': np.array([[-0.0010, -0.0239,  1.0131],
                    [-1.0149,  0.0190, -0.0020],
                    [-0.0138, -1.0119, -0.0184]])},
    {'w': 0,  'T': np.array([-88.184, 35.130, 463.055]),
     'A': np.array([[ 0.0211, -0.0353,  1.0336],
                    [-1.0144,  0.0010, -0.0012],
                    [-0.0169, -1.0141, -0.0328]])},
    {'w': -90, 'T': np.array([-84.055, 26.717, 463.930]),
     'A': np.array([[ 0.0043, -0.0238,  1.0226],
                    [-1.0063,  0.0166,  0.0104],
                    [-0.0152, -1.0147, -0.0364]])},
]
# 固定使用 w=+90 锚点的相机偏移(纱锭抓放动作强制用这一组, 不走w分档);
# 配套旋转矩阵即 config.vectorA(已设为 CAM_CALIB[0]['A']), 与 use_w_calib=False 搭配使用
CAM_T_W90 = CAM_CALIB[0]['T']


def ang_dist(a,b):#两个角度的最小夹角(度), 范围[0,180], 处理绕圈
    return abs(((a-b+180.0)%360.0)-180.0)


def pick_camera_calib(ident_euler):#按ident_euler['w']与各锚点w的角距离就近选取一组标定
    w = float(ident_euler['w'])
    return min(CAM_CALIB,key=lambda c: ang_dist(w,c['w']))


def resolve_cam_calib(ident_euler,camera_T,use_w_calib=True):#返回本次使用的(camera_T, 旋转矩阵)
    if USE_W_BASED_CALIB and use_w_calib:
        e = pick_camera_calib(ident_euler)
        return e['T'], e['A']
    return camera_T, config.vectorA

"""
ident_point 识别点
visual_coordinate 视觉坐标
ident_euler 识别姿态
camera_T 相机偏移矩阵
函数名：获取物体的实际位置
"""
def GetRealPoint(ident_point,visual_coordinate,ident_euler,camera_T,use_w_calib=True):#获取物体的实际位置
    # use_w_calib=True: 按ident_euler['w']就近选取分档标定; False: 用传入camera_T与config.vectorA
    camera_T,vectorA = resolve_cam_calib(ident_euler,camera_T,use_w_calib)
    visual_raw = VIS_COORD_TO_RAW@visual_coordinate
    config.log.logger.info(f"GetRealPoint: ident_euler={ident_euler}, visual_coordinate={visual_coordinate}, visual_raw={visual_raw}, 相机偏移={camera_T}")

    camera_T_R = revolve(ident_euler,camera_T)
    visual_coordinate_R = revolve(ident_euler,vectorA@visual_raw)   
    real_point = ident_point + camera_T_R + visual_coordinate_R 
    return copy.deepcopy(real_point)


def GetFlapMidPoint(p1, p2, p3):#三个共线检测点中取相距最远的两个端点，返回(中点, 端点A, 端点B)
    pts = [np.asarray(p, dtype=float) for p in (p1, p2, p3)]
    d01 = np.linalg.norm(pts[0] - pts[1])
    d02 = np.linalg.norm(pts[0] - pts[2])
    d12 = np.linalg.norm(pts[1] - pts[2])
    if d01 >= d02 and d01 >= d12:
        a, b = pts[0], pts[1]
    elif d02 >= d12:
        a, b = pts[0], pts[2]
    else:
        a, b = pts[1], pts[2]
    return (a + b) / 2, a, b

"""
real_point 物体的实际位置
clamp_euler 夹爪夹取姿态
clamp_T 夹爪偏移矩阵
函数名：获取夹取点
"""
def GetThePinchPoint(real_point,clamp_euler,clamp_T):#获取夹取点
    clamp_T_R = revolve(clamp_euler,clamp_T)    
    clamp_point = real_point - clamp_T_R
    return copy.deepcopy(clamp_point)

"""
real_point 物体的实际点位
camera_T 相机偏移
ident_euler 二次识别时的姿态
hight 再次识别物体，相机与物体的高度
函数名：获取再次识别点
"""
def GetTwiceIdentPoint(real_point,camera_T,ident_euler,hight,use_w_calib=True):#获取二次识别点位
    camera_T,vectorA = resolve_cam_calib(ident_euler,camera_T,use_w_calib)#旋转矩阵
    config.log.logger.info(f"GetTwiceIdentPoint: ident_euler={ident_euler}, hight={hight}, 相机偏移={camera_T}")
    vector_target = revolve(ident_euler,vectorA@np.array([0,0,hight]))
    camera_T_R = revolve(ident_euler,camera_T)
    twice_ident_point = real_point - vector_target - camera_T_R    
    config.log.logger.info(f"GetTwiceIdentPoint: real_point={real_point}, twice_ident_point={twice_ident_point}")
    return copy.deepcopy(twice_ident_point)

"""
carton_numder： 纸箱编码
函数名：GetParameter()  
获取箱数
"""
def GetParameter(carton_numder):
    order = []
    Longsidecoe = 0 #
    Shortsidecoe = 0
    rule = 0
    count = 0
    surface_gap = 10  # 纱锭与纸皮表面间距(mm)：纱锭夹取偏移 vector12 的 x = 260 - surface_gap，按纸箱型号在下面各分支覆盖
    # 托盘去除放置位: 按"每侧倒数序号"定位(1=该侧最后一个放置位), 左右分开配置; 空列表=不去除
    put_remove_index_left = []   # 左侧列需要去除的倒数序号, 如[5]=左侧倒数第5个
    put_remove_index_right = []  # 右侧列需要去除的倒数序号, 如[1]=右侧倒数第1个
    placement_width_mm = 0        # 放置位检测半区宽度(mm)，>0 时覆盖视觉默认1050
    placement_left_height_mm = 0  # 左半区放置位检测高度(mm)，>0 时覆盖视觉默认800
    placement_right_height_mm = 0 # 右半区放置位检测高度(mm)，>0 时覆盖视觉默认700
    placement_add_d_mm = 0        # 放置位网格余量(mm)，>0 时覆盖视觉默认 PLACEMENT_ADD_D_MM=30
    placement_center_x_mm = 0     # 放置位检测中心X(mm)，配合 full_pallet_region 使用
    placement_center_y_mm = 0     # 放置位检测中心Y(mm)，配合 full_pallet_region 使用
    full_pallet_region = 0        # 1=按整托盘单次识别所有放置位(不做左右半区两次识别)
    full_pallet_remove = []       # 整托盘模式下要去除的1-based序号(40格中去掉4格 -> 36格)
    box_len = 0   # 规格纸箱长(mm, 取自 box_type.yaml 每行前2个参数)，0=不做尺寸校验
    box_wid = 0   # 规格纸箱宽(mm)，0=不做尺寸校验
    if carton_numder == 1:                #百宏 83/72
        spindle_od = 215
        spindle_id = 65
        Hight = 300

    if carton_numder == 2:                #百宏 55/72 
        spindle_od = 185
        spindle_id = 65
        Hight = 300

    if carton_numder == 3:                #A-21 鑫森44drex/36f             
        spindle_od = 180
        spindle_id = 65
        Hight = 317

    if carton_numder == 4:               #鑫森(环保纱) 22/24（8粒）
        spindle_od = 150
        spindle_id = 65
        Hight = 314
        Shortsidecoe = 0.5


    if carton_numder == 5:              #百宏 33/36
        spindle_od = 185
        spindle_id = 65
        Hight = 306

    if carton_numder == 7:             #鑫森 22/24    长560  宽380
        spindle_od = 145
        spindle_id = 65
        Hight = 315
        Shortsidecoe = 0.6
        order = np.array([2,5,0,1,3,4,6,7])

    if carton_numder == 8:             #百宏 110/84 
        spindle_od = 165
        spindle_id = 65
        Hight = 304

    if carton_numder == 9:             #百宏 83/36 
        spindle_od = 220
        spindle_id = 65
        Hight = 305
    
    if carton_numder == 10:             #翔鹭化纤 111/096
        spindle_od = 190
        spindle_id = 65
        Hight = 315
        Shortsidecoe = 0.6
        order = np.array([2,5,0,1,3,4,6,7])
        
    if carton_numder == 11:             #鑫森 78/48 
        spindle_od = 210
        spindle_id = 65
        Hight = 310
        
    if carton_numder == 12:             #百宏 111/144 
        spindle_od = 225
        spindle_id = 65
        Hight = 310
        
    if carton_numder == 13:               #鑫森78drex/48f DTY全消光（环保纱）
        spindle_od = 210
        spindle_id = 65
        Hight = 313
        
    if carton_numder == 14:               #A-17鑫森33/36 DTY全消光（环保纱）
        spindle_od = 170
        spindle_id = 65
        Hight = 316
        
    if carton_numder == 15:               #鑫森(环保纱) 22/24 (12粒)
        spindle_od = 150
        spindle_id = 65
        Hight = 300

    if carton_numder == 16:               #锦纶 鑫源丝 44/48 (12粒)
        spindle_od = 150
        spindle_id = 65
        Hight = 318
        Shortsidecoe = 0.33
        
    if carton_numder == 22:               #鑫森78drex/48f DTY全消光（环保纱）
        spindle_od = 140
        spindle_id = 130
        Hight = 310
        Longsidecoe = 0.22
    if carton_numder == 23:               #鑫森78drex/48f DTY全消光（环保纱）
        spindle_od = 140
        spindle_id = 130
        Hight = 310
        Longsidecoe = 0.22
    if carton_numder == 24:               #嘉华 AS40341-ZXK 11010225
        spindle_od = 210
        spindle_id = 65
        Hight = 300
        count = 6
        Longsidecoe = 0.22
        surface_gap = 15  # 纱锭与纸皮表面间距15mm → vector12 x = 260-15 = 245
        box_len = 700                         # 规格纸箱长: box_type.yaml 2.D嘉华尼龙35 11010225 [700,475,320,4]
        box_wid = 475                         # 规格纸箱宽
        order = np.array([0,2,1,3,4,5])
    if carton_numder == 25:               #盛虹 11010103
        spindle_od = 235
        spindle_id = 65
        Hight = 305
        count = 6
        Longsidecoe = 0.22
        surface_gap = 10  # 纱锭与纸皮表面间距10mm → vector12 x = 260-10 = 250
        box_len = 705                         # 规格纸箱长: box_type.yaml 2.0盛虹34 S095 11010103 [705,490,300,4]
        box_wid = 490                         # 规格纸箱宽
        order = np.array([0,2,1,3,4,5])
    if carton_numder == 26:               #百宏 09R8883D 11010222
        spindle_od = 200
        spindle_id = 70
        Hight = 295
        count = 7
        Longsidecoe = 0.22
        # order = np.array([0,1,5,6,2,3,4])
        # order = np.array([0,1,2,3,4,5,12,13,14,15,16,17,6,7,8,9,10,11])
    if carton_numder == 27:               #百宏 11020065 85F4616
        spindle_od = 330
        spindle_id = 135
        Hight = 98
        count = 4
        Longsidecoe = 0.22
    if carton_numder == 28:               #鑫森 11010186 GDF76H505
        spindle_od = 215
        spindle_id = 65
        Hight = 290
        count = 6
        Longsidecoe = 0.35
        surface_gap = 8   # 纱锭与纸皮表面间距8mm → vector12 x = 260-8 = 252
        order = np.array([0,2,1,3,4,5])
        box_len = 670                         # 规格纸箱长: box_type.yaml 2.0鑫森37 11010186 [670,455,310,4]
        box_wid = 455                         # 规格纸箱宽
    if carton_numder == 30:               #盛虹 11010103
        # spindle_od = 235
        # spindle_id = 65
        # Hight = 305
        # count = 1
        # Longsidecoe = 0.22
        spindle_od = 210
        spindle_id = 65
        Hight = 300
        count = 4
        Longsidecoe = 0.22
        order = np.array([0,2,1,3,4,5])
        # count = 1
    if carton_numder == 31:               #在回收小版纱锭  GDF45001S
        spindle_od = 180
        spindle_id = 67
        Hight = 290
        count = 6
        Longsidecoe = 0.22
        surface_gap = 8   # 纱锭与纸皮表面间距8mm → vector12 x = 260-8 = 252
        order = np.array([0,2,1,3,4,5])
    if carton_numder == 32:               #鑫森 44dtex/36f  DF43503Z
        spindle_od = 180
        spindle_id = 70
        Hight = 297
        count = 6
        Longsidecoe = 0.22
        surface_gap = 6   # 纱锭与纸皮表面间距6mm → vector12 x = 260-6 = 254
        order = np.array([0,2,1,3,4,5])
        # 一托盘放36个DF43503Z(托盘1610×1100mm):
        # 单独识别整托盘: 8列×5行=40格(间距180+15=195mm), 去除4个边缘格 -> 36个
        put_remove_index_left = []
        put_remove_index_right = []
        placement_width_mm = 1610
        placement_left_height_mm = 1100
        placement_right_height_mm = 1100
        placement_add_d_mm = 15              # spacing=195mm, 外廓1545×960mm
        placement_center_x_mm = 0
        placement_center_y_mm = 0
        full_pallet_region = 1
        # 8列×5行=40格; 去掉第1/8/33/40号四个角落格 -> 36格
        full_pallet_remove = [1, 8, 33, 40]
        box_len = 560                         # 规格纸箱长: box_type.yaml 鑫森38 44dtex/36f DF43503Z [560,385,305,6]
        box_wid = 385                         # 规格纸箱宽
        
    if carton_numder == 10000:               #A-17鑫森33/36 DTY全消光（环保纱）
        spindle_od = 205
        spindle_id = 65
        Hight = 316

    return spindle_id,spindle_od,Hight,Longsidecoe,Shortsidecoe,order,rule,count,surface_gap,put_remove_index_left,put_remove_index_right,placement_width_mm,placement_left_height_mm,placement_right_height_mm,placement_add_d_mm,placement_center_x_mm,placement_center_y_mm,full_pallet_region,full_pallet_remove,box_len,box_wid

"""
vector0 识别姿态
euler0 识别角度
函数名：首次识别纸箱  
"""
def IdentificationAction1(ident_point,ident_euler,hight):
    poss = []               
    #hight = 950
    startPos = copy.deepcopy(config.currentPos)
    EndPos = {'x':ident_point[0],'y':ident_point[1],'z':hight,'u':ident_euler['u'],'v':ident_euler['v'],'w':ident_euler['w']}               
    trans,poss_arm = route_planning(startPos,EndPos,hight)
    poss = copy.deepcopy(poss_arm)
    poss.append({'x':int(ident_point[0]*1000),'y':int(ident_point[1]*1000),'z':int(ident_point[2]*1000),'u':int(ident_euler['u']*1000),'v':int(ident_euler['v']*1000),'w':int(ident_euler['w']*1000)}) 
    for p in poss:
        if not CheckLimit(p, "IdentificationAction1"):
            return False
    if config.currentPos['ID'] == 4:
        links = config.setLinks.links_action22(poss)
        # input("暂停")
    else:
        links = config.setLinks.links_action2(poss)
    return links
def IdentificationAction2(ident_point,ident_euler,hight):
    poss = []               
    #hight = 950
    startPos = copy.deepcopy(config.currentPos)
    EndPos = {'x':ident_point[0],'y':ident_point[1],'z':hight,'u':ident_euler['u'],'v':ident_euler['v'],'w':ident_euler['w']}               
    trans,poss_arm = route_planning(startPos,EndPos,hight)
    poss = copy.deepcopy(poss_arm)
    poss.append({'x':int(ident_point[0]*1000),'y':int(ident_point[1]*1000),'z':int(ident_point[2]*1000),'u':int(ident_euler['u']*1000),'v':int(ident_euler['v']*1000),'w':int(ident_euler['w']*1000)}) 
    for p in poss:
        if not CheckLimit(p, "IdentificationAction2"):
            return False
    # links = config.setLinks.links_action2(poss)
    # return links
    if config.currentPos['ID'] == 4:
        links = config.setLinks.links_action22(poss)
        # input("暂停")
    else:
        links = config.setLinks.links_action2(poss)
    return links

def IdentificationAction3(ident_point,ident_euler,hight):
    poss = []               
    #hight = 950
    startPos = copy.deepcopy(config.currentPos)
    EndPos = {'x':ident_point[0],'y':ident_point[1],'z':hight,'u':ident_euler['u'],'v':ident_euler['v'],'w':ident_euler['w']}               
    trans,poss_arm = route_planning3_auto(startPos,EndPos,hight,lower_x=0,n_points=6)
    poss = copy.deepcopy(poss_arm)
    poss.append({'x':int(ident_point[0]*1000),'y':int(ident_point[1]*1000),'z':int(ident_point[2]*1000),'u':int(ident_euler['u']*1000),'v':int(ident_euler['v']*1000),'w':int(ident_euler['w']*1000)}) 
    for p in poss:
        if not CheckLimit(p, "IdentificationAction3"):
            return False
    # links = config.setLinks.links_action2(poss)
    # return links
    if config.currentPos['ID'] == 4:
        links = config.setLinks.links_action22(poss)
        # input("暂停")
    else:
        links = config.setLinks.links_action2(poss)
    return links
#纯旋转动作（不变位置，只旋转姿态，不经过route_planning避免限位）
def RotationAction(ident_point,ident_euler,hight):
    poss = []
    #第1点：在高处旋转到目标姿态
    poss.append({'x':int(ident_point[0]*1000),'y':int(ident_point[1]*1000),'z':int(hight*1000),'u':int(ident_euler['u']*1000),'v':int(ident_euler['v']*1000),'w':int(ident_euler['w']*1000)})
    #第2点：下降到目标高度
    poss.append({'x':int(ident_point[0]*1000),'y':int(ident_point[1]*1000),'z':int(ident_point[2]*1000),'u':int(ident_euler['u']*1000),'v':int(ident_euler['v']*1000),'w':int(ident_euler['w']*1000)})
    links = config.setLinks.links_action2(poss)
    return links
#切中缝轨迹计算
def BuildSlittingTrajectory(sorted_points,carton_dir=0,carton_height=2):
    """由切缝原始点(sorted_data)计算切中缝轨迹(两刀: 第一刀 中间->头, 第二刀 中间->尾)
       每刀: 起点抬+100 -> 沿缝切 -> 终点抬+30; 长缝两端各延长ext mm(延伸点顶替原首/尾点)
       返回 poss(元素为{'x','y','z'}, 单位mm*1000, 已含z偏量); 不修改入参, 不下发动作
       供 SlittingAction 与 CS1 测试共用, 保证两者轨迹口径一致
    """
    pts = [np.array(q) for q in sorted_points]
    # 长缝两端各延长ext mm(共+30): 延伸点顶替原首/尾点, 总点数不变(轨迹仍45点→3块下发)
    # 只影响长缝切割轨迹; sorted_data 不改动, 故短缝(vector14/vector15)与翻页长度Lenth仍用原始端点
    ext = 15.0
    ext_start = pts[0].copy(); ext_start[0] -= ext
    ext_end = pts[-1].copy(); ext_end[0] += ext
    config.log.logger.info(f'切缝两端各延长{ext}mm(顶替首尾点): 起点{pts[0]}->{ext_start}, 终点{pts[-1]}->{ext_end}')
    pts = [ext_start] + pts[1:-1] + [ext_end]
    mid = len(pts)//2
    traj = []
    for stroke in (pts[:mid+1][::-1], pts[mid:]):
        traj.append(stroke[0]+np.array([0,0,100]))
        traj.extend(stroke)
        traj.append(stroke[-1]+np.array([0,0,30]))
    # 切中缝统一偏量: 右侧箱(carton_dir==1)两层(carton_height==2)降8mm, 一层(carton_height==1)降5mm, 其他降3mm
    if carton_dir == 1 and carton_height == 2:
        z_offset = 11000
    elif carton_dir == 1 and carton_height == 1:
        z_offset = 8000
    else:
        z_offset = 5000
    poss = []
    for p in traj:
        poss.append({'x':int(p[0]*1000),'y':int(p[1]*1000),'z':int(p[2]*1000)-z_offset})
    config.log.logger.info(f"切中缝轨迹计算(偏量z-{z_offset/1000:.0f}mm, carton_dir={carton_dir}, carton_height={carton_height}, 共{len(poss)}点, 中间索引={mid})")
    return poss

#切缝动作
def SlittingAction(sorted_data,euler10,carton_dir=0,carton_height=2):
    poss = []
    # 首次调用把整条缝重排成两刀轨迹, 按MAXPTS分块存入sorted_data逐块下发;
    # 块用dict包装以便与点区分; sorted_data清空时调用方(len==0)自动进入action 8
    MAXPTS = 15
    if len(sorted_data) > 0 and not isinstance(sorted_data[0], dict):
        poss_all = BuildSlittingTrajectory(sorted_data,carton_dir,carton_height)
        sorted_data[:] = [{'pts': poss_all[i:i+MAXPTS]} for i in range(0,len(poss_all),MAXPTS)]
        config.log.logger.info(f'SlittingAction 重排为两刀, 共{len(poss_all)}点, 分{len(sorted_data)}块下发(每块<={MAXPTS}点)')
    poss = copy.deepcopy(sorted_data.pop(0)['pts'])
    for p in poss:
        p['u'] = int(euler10['u']*1000)
        p['v'] = int(euler10['v']*1000)
        p['w'] = int(euler10['w']*1000)
    config.log.logger.info(f"SlittingAction 切中缝轨迹(carton_dir={carton_dir}, carton_height={carton_height}, 共{len(poss)}点, 剩余块={len(sorted_data)}): {poss}")
    for i in range(0,len(poss)):
        ok, adj_p = AdjustPosByLimit(poss[i], "SlittingAction", adjust_axis='x')
        if not ok:
            return False
        if adj_p != poss[i]:
            poss[i] = adj_p
    links = config.setLinks.links_action4(poss)
    return links

def CS1RecordTrajectory(poss,carton_dir=0,carton_height=2):
    """CS1 切缝重复性测试: 记录本次切中缝轨迹, 并与"基准轨迹"比较(只统计, 不下发切缝动作)
       基准轨迹 = 首次成功的轨迹采集(该次识别点不做扰动, 即"正常数据"); 之后所有次数都与这条基准比较
       判据: 逐点差值(本次-基准)按轴各自排序, 去掉最大/最小各 trim 个点(默认5)后, 取剩余点平均,
             该平均偏差与容差比较; 任一端平均超限即判该次为"中缝错误"
       容差: x<=config.cs1_tol_x, y<=config.cs1_tol_y, z<=config.cs1_tol_z (mm)
       逐点超差明细也会写log, 并累计"测试次数/中缝错误次数/各轴超差次数"
       返回 True=全部测试次数已完成
    """
    trim = max(int(getattr(config, 'cs1_trim_count', 5)), 0)   # 每轴去掉最大/最小各trim个点(去极值)
    group_size = max(int(getattr(config, 'cs1_group_size', 10)), 1)
    total = int(getattr(config, 'cs1_total_rounds', group_size))
    tol_x = float(getattr(config, 'cs1_tol_x', 20))
    tol_y = float(getattr(config, 'cs1_tol_y', 3))
    tol_z = float(getattr(config, 'cs1_tol_z', 4))
    config.cs1_round += 1
    rnd = config.cs1_round
    group_no = (rnd - 1) // group_size + 1
    group_pos = (rnd - 1) % group_size + 1
    pts = list(poss)
    config.log.logger.info(f"CS1 第{rnd}/{total}次(第{group_no}组第{group_pos}次) 切中缝轨迹: 共{len(pts)}点, "
                           f"首点={pts[0]}, 末点={pts[-1]}, carton_dir={carton_dir}, carton_height={carton_height}")
    error_flag = False
    if config.cs1_baseline is None:
        # 首次成功的轨迹采集作为全局基准(该次识别点不扰动, 即用正常数据获取中缝基准)
        config.cs1_baseline = copy.deepcopy(pts)
        config.log.logger.info(f"CS1 基准轨迹(第{rnd}次, 识别点未扰动)已记录: 共{len(pts)}点, 首点={pts[0]}, 末点={pts[-1]}")
    else:
        base = config.cs1_baseline
        if len(base) != len(pts):
            error_flag = True
            config.log.logger.warning(f"CS1 第{rnd}次 轨迹点数与基准不一致(基准{len(base)}点/本次{len(pts)}点), 记为中缝错误")
        else:
            n = len(pts)
            core_n = n - 2*trim if n > 2*trim else n      # 去极值后剩余点数
            dev = {'x': [], 'y': [], 'z': []}
            for k in range(n):
                dev['x'].append((pts[k]['x'] - base[k]['x']) / 1000.0)
                dev['y'].append((pts[k]['y'] - base[k]['y']) / 1000.0)
                dev['z'].append((pts[k]['z'] - base[k]['z']) / 1000.0)
            tol = {'x': tol_x, 'y': tol_y, 'z': tol_z}
            mean_dev = {}
            max_abs = {}
            point_over = {}
            for ax in ('x', 'y', 'z'):
                vals = sorted(dev[ax])
                core = vals[trim:trim+core_n]              # 去掉最大/最小各trim个点
                mean_dev[ax] = sum(core) / len(core) if core else 0.0
                max_abs[ax] = max(abs(v) for v in vals)
                point_over[ax] = sum(1 for v in vals if abs(v) > tol[ax])
                if abs(mean_dev[ax]) > tol[ax]:
                    config.cs1_exceed_axis[ax] += 1        # 按"轮次"累计该轴超差次数
            over_axis = [ax for ax in ('x', 'y', 'z') if abs(mean_dev[ax]) > tol[ax]]
            error_flag = bool(over_axis)
            cfg_desc = f"去极值(每轴去掉最大/最小各{trim}点, 中间{core_n}点取平均)"
            ref_desc = (f"逐点最大偏差 x={max_abs['x']:.2f} y={max_abs['y']:.2f} z={max_abs['z']:.2f}mm, "
                        f"逐点超差点 x={point_over['x']} y={point_over['y']} z={point_over['z']}")
            if error_flag:
                config.log.logger.warning(f"CS1 第{rnd}次 与基准(第1次)比较 {cfg_desc}: 平均偏差 "
                                          f"x={mean_dev['x']:+.2f} y={mean_dev['y']:+.2f} z={mean_dev['z']:+.2f} mm "
                                          f"(限值 x<={tol_x}/y<={tol_y}/z<={tol_z}) → 超差轴={over_axis}, 记为中缝错误; 参考: {ref_desc}")
            else:
                config.log.logger.info(f"CS1 第{rnd}次 与基准(第1次)比较 {cfg_desc}: 平均偏差 "
                                       f"x={mean_dev['x']:+.2f} y={mean_dev['y']:+.2f} z={mean_dev['z']:+.2f} mm "
                                       f"(限值 x<={tol_x}/y<={tol_y}/z<={tol_z}) → 全部在容差内; 参考: {ref_desc}")
            # 逐点超差明细(便于定位): 该点任一轴逐点超限就记录
            for k in range(n):
                if abs(dev['x'][k]) > tol_x or abs(dev['y'][k]) > tol_y or abs(dev['z'][k]) > tol_z:
                    config.log.logger.warning(f"CS1 第{rnd}次 逐点超差明细: 点{k+1}/{n} "
                                              f"Δx={dev['x'][k]:+.2f}mm Δy={dev['y'][k]:+.2f}mm Δz={dev['z'][k]:+.2f}mm "
                                              f"(基准={base[k]}, 本次={pts[k]})")
    if error_flag:
        config.cs1_error_rounds += 1
    # 每组结束/全部结束输出累计统计
    if group_pos == group_size or rnd >= total:
        config.log.logger.info(f"CS1 统计(第{group_no}组第{group_pos}次后): 已完成测试{rnd}次, 中缝错误{config.cs1_error_rounds}次, "
                               f"无效{config.cs1_invalid_rounds}次, 超差轴次数 x={config.cs1_exceed_axis['x']} y={config.cs1_exceed_axis['y']} z={config.cs1_exceed_axis['z']}")
    if rnd >= total:
        config.log.logger.info(f"===== CS1 切缝重复性测试结束: 共测试{rnd}次(每组{group_size}次, 共{group_no}组, 基准1次不参与比较); "
                               f"判据=去极值(每轴去掉最大/最小各{trim}点)后中间{core_n}点平均偏差, x<={tol_x}/y<={tol_y}/z<={tol_z}mm; "
                               f"中缝错误{config.cs1_error_rounds}次, 无效{config.cs1_invalid_rounds}次, "
                               f"错误率={config.cs1_error_rounds / max(rnd, 1) * 100:.1f}%, "
                               f"超差轴次数 x={config.cs1_exceed_axis['x']} y={config.cs1_exceed_axis['y']} z={config.cs1_exceed_axis['z']} =====")
        return True
    return False



def CS23RecordNotice(mode):
    """CS2/CS3 翻页识别重复性测试: 记录本次翻页识别结果并与期望 notice 组合比较
       mode='CS2' 期望 notice1=1,notice2=1,notice3=0,notice4=0; mode='CS3' 期望 notice1..4 全为1
       第1次识别位不扰动(由动作202/14里控制), 之后每次 ±CS23_PERTURB_MM; 第1次同样计入测试次数/错误次数
       返回 True=全部测试次数已完成
    """
    group_size = max(int(getattr(config, 'cs23_group_size', 10)), 1)
    total = int(getattr(config, 'cs23_total', group_size))
    expect = (1, 1, 0, 0) if mode == 'CS2' else (1, 1, 1, 1)
    got = (config.notice1, config.notice2, config.notice3, config.notice4)
    config.cs23_round += 1
    rnd = config.cs23_round
    group_no = (rnd - 1) // group_size + 1
    group_pos = (rnd - 1) % group_size + 1
    diff = [nm for nm, e, g in (('notice1', expect[0], got[0]), ('notice2', expect[1], got[1]),
                                ('notice3', expect[2], got[2]), ('notice4', expect[3], got[3])) if e != g]
    head = (f"{mode} 第{rnd}/{total}次(第{group_no}组第{group_pos}次) 翻页识别: "
            f"notice1={got[0]} notice2={got[1]} notice3={got[2]} notice4={got[3]}, "
            f"期望 notice1={expect[0]} notice2={expect[1]} notice3={expect[2]} notice4={expect[3]}")
    if diff:
        config.cs23_error_rounds += 1
        config.log.logger.warning(f"{head} → 不符项={diff}, 记为该次错误; 累计测试{rnd}次 错误{config.cs23_error_rounds}次")
    else:
        config.log.logger.info(f"{head} → 与期望一致; 累计测试{rnd}次 错误{config.cs23_error_rounds}次")
    if group_pos == group_size or rnd >= total:
        config.log.logger.info(f"{mode} 统计(第{group_no}组第{group_pos}次后): 已完成测试{rnd}次, 翻页识别错误{config.cs23_error_rounds}次, "
                               f"错误率={config.cs23_error_rounds / max(rnd, 1) * 100:.1f}%")
    if rnd >= total:
        config.log.logger.info(f"===== {mode} 翻页识别重复性测试结束: 共测试{rnd}次(每组{group_size}次, 共{group_no}组), "
                               f"错误{config.cs23_error_rounds}次, 错误率={config.cs23_error_rounds / max(rnd, 1) * 100:.1f}% =====")
        return True
    return False


def CS56Record(mode, error_flag, detail, baseline=False):
    """CS5/CS6 识别重复性测试: 轮次计数 + 分组统计 + 结束判定
       error_flag: None=本轮无有效结果(计入测试次数, 不计错误), True=与基准不符, False=与基准一致
       baseline: True=本轮为该位置首次识别(不扰动, 采集基准), 只计入次数, 既不比较也不计错误/无效
       返回 True=全部测试次数已完成
    """
    group_size = max(int(getattr(config, 'cs56_group_size', 10)), 1)
    total = int(getattr(config, 'cs56_total', group_size))
    config.cs56_round += 1
    rnd = config.cs56_round
    group_no = (rnd - 1) // group_size + 1
    group_pos = (rnd - 1) % group_size + 1
    head = f"{mode} 第{rnd}/{total}次(第{group_no}组第{group_pos}次)"
    if baseline:
        config.log.logger.info(f"{head}: {detail} → 基准采集(识别位不扰动, 不参与比较); 累计测试{rnd}次 错误{config.cs56_error}次")
    elif error_flag is None:
        config.cs56_invalid += 1
        config.log.logger.warning(f"{head}: {detail} → 本轮无有效结果, 计入测试次数但不计错误; 累计测试{rnd}次 错误{config.cs56_error}次")
    elif error_flag:
        config.cs56_error += 1
        config.log.logger.warning(f"{head}: {detail} → 与基准不符, 记为该次错误; 累计测试{rnd}次 错误{config.cs56_error}次")
    else:
        config.log.logger.info(f"{head}: {detail} → 与基准一致; 累计测试{rnd}次 错误{config.cs56_error}次")
    if group_pos == group_size or rnd >= total:
        config.log.logger.info(f"{mode} 统计(第{group_no}组第{group_pos}次后): 已完成测试{rnd}次, 与基准不符{config.cs56_error}次, "
                               f"无效{config.cs56_invalid}次, 错误率={config.cs56_error / max(rnd, 1) * 100:.1f}%")
    if rnd >= total:
        config.log.logger.info(f"===== {mode} 识别重复性测试结束: 共测试{rnd}次(每组{group_size}次, 共{group_no}组), "
                               f"与基准不符{config.cs56_error}次, 无效{config.cs56_invalid}次, "
                               f"错误率={config.cs56_error / max(rnd, 1) * 100:.1f}% =====")
        config.cs56_mode = ''      # 测试结束, 退出测试模式
        config.cs5_mode = False
        config.cs6_mode = False
        return True
    return False


def CS5Advance():
    """CS5 当前样本记录完后的推进:
       1) 本位置还没跑够 -> 以"第二识别中心基准"为原点做 ±CS56_PERTURB_MM 扰动, 下发下一轮识别(返回 2)
       2) 本位置跑够 -> 切换到 CS5_CARTON_LIST 的下一个"左右+层"位置(返回 1, 由调用处更新 carton_dir/carton_height)
       3) 位置全部跑完 -> 测试结束(返回 1000)
       扰动后识别位超出限位时重抽最多6次, 仍不行则计入一次"无效"后继续
    """
    while True:
        config.cs5_pos_round += 1
        if config.cs5_pos_round < config.cs5_per_pos:
            for _ in range(6):
                center = copy.deepcopy(config.cs5_center_base)
                dpx = random.uniform(-config.cs56_perturb_mm, config.cs56_perturb_mm)
                dpy = random.uniform(-config.cs56_perturb_mm, config.cs56_perturb_mm)
                dpz = random.uniform(-config.cs56_perturb_mm, config.cs56_perturb_mm)
                center[0] += dpx; center[1] += dpy; center[2] += dpz
                links = IdentificationAction1(center, config.cs5_euler, center[2])
                if links is not False:
                    config.cs5_ident_pose = center
                    config.links = IdentificationCmd1(links, 9)
                    config.box = []
                    config.log.logger.info(f"CS5 第{config.cs56_round+1}次 第二识别中心扰动(±{config.cs56_perturb_mm}mm): "
                                           f"基准中心={config.cs5_center_base}, Δx={dpx:.2f} Δy={dpy:.2f} Δz={dpz:.2f}, "
                                           f"扰动后={center}, euler={config.cs5_euler}")
                    return 2
            config.log.logger.warning("CS5 扰动后识别位连续超出限位(6次), 记为该次无效")
            CS56Record('CS5', None, "扰动后识别位超出限位, 无法识别")
            continue
        # 本位置跑够, 切换下一个"左右+层"位置
        config.cs5_pos_idx += 1
        config.cs5_ref = None
        config.cs5_pos_round = 0
        config.cs5_base_retry = 0
        config.cs5_stage = 'first'
        if config.cs5_pos_idx >= len(config.cs5_positions):
            return 1000
        d, h = config.cs5_positions[config.cs5_pos_idx]
        config.log.logger.info(f"CS5 切换到位置{config.cs5_pos_idx+1}/{len(config.cs5_positions)}: carton_dir={d}, carton_height={h} "
                               f"(0=左侧箱/1=右侧箱, 层{h+1})")
        return 1


def CS4RecordAndAdvance(clamp_point=None, skipped=False):
    """CS4 单个纱锭抓取值重复性测试: 记录当前纱锭抓取值并与基准(第1次遍历)比较, 然后推进纱锭/遍历计数
       第1次遍历识别位不扰动, 采集每个纱锭抓取值基准; 之后每次遍历识别位 x/y±CS4_PERTURB_XY, z±CS4_PERTURB_Z
       计数口径: 每锭每次计1次"测试", 抓取值任一轴偏差 > CS4_TOL_MM 即记1次"错误"(未识别到也算错误)
       返回下一个动作: 18=继续识别下一个纱锭, 1000=测试结束
    """
    tol = float(getattr(config, 'cs4_tol', 10))
    total_sp = len(config.cs4_spindles)
    idx = config.cs4_idx
    rnd = config.cs4_round
    config.cs4_test_count += 1
    if rnd == 1:
        # 基准遍历: 记录该锭抓取值基准
        while len(config.cs4_refs) <= idx:
            config.cs4_refs.append(None)
        config.cs4_refs[idx] = None if skipped else copy.deepcopy(clamp_point)
        if skipped:
            config.cs4_error_count += 1
            config.cs4_pass_err += 1
            config.log.logger.warning(f"CS4 基准遍历 纱锭{idx+1}: 未取到抓取值(识别异常/超限), 记为错误")
        else:
            config.log.logger.info(f"CS4 基准遍历 纱锭{idx+1}: 抓取值基准={clamp_point}")
    else:
        ref = config.cs4_refs[idx] if idx < len(config.cs4_refs) else None
        if skipped or clamp_point is None:
            config.cs4_error_count += 1
            config.cs4_pass_err += 1
            config.log.logger.warning(f"CS4 第{rnd}次遍历 纱锭{idx+1}: 未取到抓取值(识别异常/超限), 记为错误; 基准={ref}")
        elif ref is None:
            config.log.logger.warning(f"CS4 第{rnd}次遍历 纱锭{idx+1}: 无基准抓取值, 跳过比较; 本次={clamp_point}")
        else:
            d = [abs(clamp_point[k] - ref[k]) / 1000.0 for k in (0, 1, 2)]
            dist = (d[0]**2 + d[1]**2 + d[2]**2) ** 0.5
            if d[0] > tol or d[1] > tol or d[2] > tol:
                config.cs4_error_count += 1
                config.cs4_pass_err += 1
                over = [nm for nm, v in (('x', d[0]), ('y', d[1]), ('z', d[2])) if v > tol]
                config.log.logger.warning(f"CS4 第{rnd}次遍历 纱锭{idx+1} 抓取值超差(容差{tol}mm): "
                                          f"Δx={d[0]:.2f} Δy={d[1]:.2f} Δz={d[2]:.2f} mm(3D={dist:.2f}), 超差轴={over}; "
                                          f"基准={ref}, 本次={clamp_point}")
            else:
                config.log.logger.info(f"CS4 第{rnd}次遍历 纱锭{idx+1} 抓取值在容差内: "
                                       f"Δx={d[0]:.2f} Δy={d[1]:.2f} Δz={d[2]:.2f} mm(3D={dist:.2f}); 基准={ref}, 本次={clamp_point}")
    # 推进纱锭/遍历
    config.cs4_idx += 1
    if config.cs4_idx < total_sp:
        return 18
    # 本次遍历结束
    group_size = max(int(getattr(config, 'cs4_group_size', 10)), 1)
    total = int(getattr(config, 'cs4_total', group_size))
    group_no = (rnd - 1) // group_size + 1
    group_pos = (rnd - 1) % group_size + 1
    config.log.logger.info(f"CS4 第{rnd}/{total}次遍历(第{group_no}组第{group_pos}次) 完成: 本箱{total_sp}个纱锭, "
                           f"本次遍历超差{config.cs4_pass_err}个; 累计测试{config.cs4_test_count}次 错误{config.cs4_error_count}次")
    if group_pos == group_size or rnd >= total:
        config.log.logger.info(f"CS4 统计(第{group_no}组第{group_pos}次遍历后): 已完成遍历{rnd}次, 测试{config.cs4_test_count}次, "
                               f"抓取值错误{config.cs4_error_count}次, "
                               f"错误率={config.cs4_error_count / max(config.cs4_test_count, 1) * 100:.1f}%")
    if rnd >= total:
        config.log.logger.info(f"===== CS4 单个纱锭抓取值重复性测试结束: 共{total}次遍历(x{total_sp}锭=测试{config.cs4_test_count}次), "
                               f"抓取值错误{config.cs4_error_count}次, 容差{tol}mm, "
                               f"错误率={config.cs4_error_count / max(config.cs4_test_count, 1) * 100:.1f}% =====")
        config.cs4_mode = False    # 测试结束, 退出测试模式(后续按正常任务流程)
        return 1000
    config.cs4_round += 1
    config.cs4_idx = 0
    config.cs4_pass_err = 0
    return 18



#点头切
def SlittingAction2(vector133,vector134,vector_qie,euler10_2):
    poss = []
    vector33 = copy.deepcopy(vector133)+ vector_qie
    vector34 = copy.deepcopy(vector134)+ vector_qie
    vector40 = vector33*7/8+ vector34*1/8
    vector41 = vector33*6/8+ vector34*2/8
    vector42 = vector33*5/8+ vector34*3/8
    vector43 = vector33*4/8+ vector34*4/8
    vector46 = vector33*3/8+ vector34*5/8
    vector47 = vector33*2/8+ vector34*6/8
    vector48 = vector33*1/8+ vector34*7/8
    vector49 = vector34
    vector44 = ([0,0,-13,0,0,0])#下降深度(减小10mm,浅切)
    vector45 = ([0,0,45,0,0,0])#抬高高度
    euler40 = copy.deepcopy(euler10_2)

    starhig = vector33[2]
    poss.append({'x':int(vector33[0]*1000),'y':int(vector33[1]*1000),'z':int((starhig+100)*1000),'u':int(euler40['u']*1000),'v':int(euler40['v']*1000),'w':int((euler40['w'])*1000)})
    poss.append({'x':int(vector33[0]*1000),'y':int(vector33[1]*1000),'z':int(starhig*1000),'u':int(euler40['u']*1000),'v':int(euler40['v']*1000),'w':int((euler40['w'])*1000)})
    poss.append({'x':int(vector40[0]*1000),'y':int(vector40[1]*1000),'z':int(starhig*1000),'u':int(euler40['u']*1000),'v':int(euler40['v']*1000),'w':int((euler40['w'])*1000)})               
    poss.append({'x':int(vector41[0]*1000),'y':int(vector41[1]*1000),'z':int(starhig*1000),'u':int(euler40['u']*1000),'v':int(euler40['v']*1000),'w':int((euler40['w'])*1000)})               
    poss.append({'x':int(vector42[0]*1000),'y':int(vector42[1]*1000),'z':int(starhig*1000),'u':int(euler40['u']*1000),'v':int(euler40['v']*1000),'w':int((euler40['w'])*1000)})                
    poss.append({'x':int(vector43[0]*1000),'y':int(vector43[1]*1000),'z':int(starhig*1000),'u':int(euler40['u']*1000),'v':int(euler40['v']*1000),'w':int((euler40['w'])*1000)})                
    poss.append({'x':int(vector34[0]*1000),'y':int(vector34[1]*1000),'z':int(starhig*1000),'u':int(euler40['u']*1000),'v':int(euler40['v']*1000),'w':int((euler40['w'])*1000)})
    poss.append({'x':int(vector44[0]*1000),'y':int(vector44[1]*1000),'z':int(vector44[2]*1000),'u':int(vector44[3]*1000),'v':int(vector44[4]*1000),'w':int(vector44[5]*1000)})
    poss.append({'x':int(vector45[0]*1000),'y':int(vector45[1]*1000),'z':int(vector45[2]*1000),'u':int(vector45[3]*1000),'v':int(vector45[4]*1000),'w':int(vector45[5]*1000)})
    poss.append({'x':int(vector46[0]*1000),'y':int(vector46[1]*1000),'z':int(starhig*1000),'u':int(euler40['u']*1000),'v':int(euler40['v']*1000),'w':int((euler40['w'])*1000)})    
    poss.append({'x':int(vector47[0]*1000),'y':int(vector47[1]*1000),'z':int(starhig*1000),'u':int(euler40['u']*1000),'v':int(euler40['v']*1000),'w':int((euler40['w'])*1000)})    
    poss.append({'x':int(vector48[0]*1000),'y':int(vector48[1]*1000),'z':int(starhig*1000),'u':int(euler40['u']*1000),'v':int(euler40['v']*1000),'w':int((euler40['w'])*1000)})    
    poss.append({'x':int(vector49[0]*1000),'y':int(vector49[1]*1000),'z':int(starhig*1000),'u':int(euler40['u']*1000),'v':int(euler40['v']*1000),'w':int((euler40['w'])*1000)}) 
    for i in range(0,len(poss)):
        # 跳过索引7和8（下降深度和抬高高度），它们是相对偏移量，不是绝对坐标
        if i == 7 or i == 8:
            continue
        ok, adj_p = AdjustPosByLimit(poss[i], "SlittingAction2", adjust_axis='x')
        if not ok:
            return False
        if adj_p != poss[i]:
            poss[i] = adj_p
    links = config.setLinks.links_action5(poss)
    return links

#翻箱动作
def MouldTurnoverAction(mouldEuler,vector_xipan,vector51,vector53,vector53_2,vector56,firstEuler,twiceEuler,derW,carton_height,derVector1,derVector2):
    euler2 = firstEuler

    vector_xipan_2 = revolve(euler2,vector_xipan)
    vector54 = vector51 + revolve({ 'u':0, 'v':0, 'w':derW},vector53)
    vector70 = vector54 - vector_xipan_2

    poss = []
    # 动态生成过渡关节位置，限制x轴移动距离不超过200mm
    default_poss0 = {'x':int(-0.038*1000),'y':int(17.407*1000),'z':int(-35.890*1000),'u':int(-0.078*1000),'v':int(34.234*1000),'w':int(0.052*1000)}
    poss.append(get_dynamic_transition_poss0(default_poss0))

    poss.append({'x':int((vector70[0]+derVector1[0])*1000),'y':int((vector70[1]+derVector1[1])*1000),'z':int((vector70[2]+250)*1000),'u':int(euler2['u']*1000),'v':int((euler2['v'])*1000),'w':int((euler2['w'])*1000)})
    poss.append({'x':int((vector70[0]+derVector1[0])*1000),'y':int((vector70[1]+derVector1[1])*1000),'z':int((vector70[2]+derVector1[2])*1000),'u':int(euler2['u']*1000),'v':int((euler2['v'])*1000),'w':int((euler2['w'])*1000)})
    poss.append({'x':int((vector70[0]+derVector2[0])*1000),'y':int((vector70[1]+derVector2[1])*1000),'z':int((vector70[2]+derVector2[2])*1000),'u':int(euler2['u']*1000),'v':int((euler2['v'])*1000),'w':int((euler2['w'])*1000)})

    vector53 = vector53_2
                
    mouldEulerLIst = []
    # 使用非线性递增：前面角度小，后面角度大，总角度保持不变
    # 使用平方函数：(i/8)^2 * 8，这样前面步长小，后面步长大
    for i in range(0,9):
        # 非线性因子：使用平方函数实现前小后大
        nonlinear_factor = (i / 8.0) ** 1.5 * 8  # 1.5次方，比线性更平缓的开始
        mouldEulerLIst.append({ 'u':mouldEuler['u']*nonlinear_factor, 'v':mouldEuler['v']*nonlinear_factor, 'w':mouldEuler['w'] })     
        
    euler2 = { 'u':(firstEuler['u']+twiceEuler['u'])/2, 'v':(firstEuler['v']+twiceEuler['v'])/2, 'w':(firstEuler['w']+twiceEuler['w'])/2} 
    vector_xipan_2 = revolve(euler2,vector_xipan)

    vector54 = vector51 + revolve(mouldEulerLIst[1],vector53)
    vector70 = vector54 - vector_xipan_2    
    poss.append({'x':int(vector70[0]*1000),'y':int(vector70[1]*1000),'z':int(vector70[2]*1000),'u':int(euler2['u']*1000),'v':int((euler2['v'])*1000),'w':int((euler2['w'])*1000)})

    euler2 = twiceEuler
    vector_xipan_2 = revolve(euler2,vector_xipan)

    vector54 = vector51 + revolve(mouldEulerLIst[2],vector53)
    vector70 = vector54 - vector_xipan_2   
    poss.append({'x':int(vector70[0]*1000),'y':int(vector70[1]*1000),'z':int(vector70[2]*1000),'u':int(euler2['u']*1000),'v':int((euler2['v'])*1000),'w':int((euler2['w'])*1000)})

    vector54 = vector51 + revolve(mouldEulerLIst[3],vector53)
    vector70 = vector54 - vector_xipan_2    
    poss.append({'x':int(vector70[0]*1000),'y':int(vector70[1]*1000),'z':int(vector70[2]*1000),'u':int(euler2['u']*1000),'v':int((euler2['v'])*1000),'w':int((euler2['w'])*1000)})

    vector54 = vector56 + revolve(mouldEulerLIst[4],vector53)
    vector54[2] = vector54[2] - 5   # 翻页弧顶降高: 弧顶(i=5)降10mm, 相邻点各降5mm(避免折角)
    vector70 = vector54 - vector_xipan_2    
    poss.append({'x':int(vector70[0]*1000),'y':int(vector70[1]*1000),'z':int(vector70[2]*1000),'u':int(euler2['u']*1000),'v':int((euler2['v'])*1000),'w':int((euler2['w'])*1000)})

    vector54 = vector56 + revolve(mouldEulerLIst[5],vector53)
    vector54[2] = vector54[2] - 15  # 翻页弧弧顶(本点即最高点), 降10mm
    config.log.logger.info(f"翻页弧顶(i=5) z={vector54[2]+10-vector_xipan_2[2]:.1f} -> {vector54[2]-vector_xipan_2[2]:.1f} (降10mm)")
    vector70 = vector54 - vector_xipan_2    
    poss.append({'x':int(vector70[0]*1000),'y':int(vector70[1]*1000),'z':int(vector70[2]*1000),'u':int(euler2['u']*1000),'v':int((euler2['v'])*1000),'w':int((euler2['w'])*1000)})

    vector54 = vector56 + revolve(mouldEulerLIst[6],vector53)
    vector54[2] = vector54[2] - 5   # 翻页弧顶降高: 弧顶(i=5)降10mm, 相邻点各降5mm(避免折角)
    vector70 = vector54 - vector_xipan_2   
    poss.append({'x':int(vector70[0]*1000),'y':int(vector70[1]*1000),'z':int(vector70[2]*1000),'u':int(euler2['u']*1000),'v':int((euler2['v'])*1000),'w':int((euler2['w'])*1000)})

    vector54 = vector56 + revolve(mouldEulerLIst[7],vector53)
    vector70 = vector54 - vector_xipan_2    
    poss.append({'x':int(vector70[0]*1000),'y':int(vector70[1]*1000),'z':int(vector70[2]*1000),'u':int(euler2['u']*1000),'v':int((euler2['v'])*1000),'w':int((euler2['w'])*1000)})

    # vector54 = vector51 + revolve(mouldEulerLIst[8],vector53)
    vector54 = vector56 + revolve(mouldEulerLIst[8],vector53) #GAI
    vector70 = vector54 - vector_xipan_2
    # 翻页结束时高度再下降20mm(原+10改为-20)
    poss.append({'x':int(vector70[0]*1000),'y':int(vector70[1]*1000),'z':int((vector70[2]-20)*1000),'u':int(euler2['u']*1000),'v':int((euler2['v'])*1000),'w':int((euler2['w'])*1000)})

    vector_xipan_2 = revolve({ 'u':euler2['u'], 'v':euler2['v'], 'w':euler2['w'] },vector_xipan)
    vector53 = (100/((vector53[0]**2+vector53[1]**2)**0.5))*vector53#
    #vector54 = vector51 + revolve(mouldEulerLIst[1]*10,vector53)
    # vector54 = vector51 + revolve( {'u':mouldEulerLIst[1]['u']*10, 'v':mouldEulerLIst[1]['v']*10, 'w':mouldEulerLIst[1]['w']*10 },vector53)
    vector54 = vector56 + revolve( {'u':mouldEuler['u']*10, 'v':mouldEuler['v']*10, 'w':mouldEuler['w']*10 },vector53)
    vector71 = vector54 - vector_xipan_2  

    poss.append({'x':int(vector71[0]*1000),'y':int(vector71[1]*1000),'z':int((vector71[2]-10)*1000),'u':int(euler2['u']*1000),'v':int(euler2['v']*1000),'w':int((euler2['w'])*1000)})
    poss.append({'x':int(vector70[0]*1000),'y':int(vector70[1]*1000),'z':int((vector70[2]-10)*1000),'u':int(euler2['u']*1000),'v':int(euler2['v']*1000),'w':int((euler2['w'])*1000)})
    poss.append({'x':int(vector70[0]*1000),'y':int(vector70[1]*1000),'z':int((vector70[2]+250)*1000),'u':int(euler2['u']*1000),'v':int(euler2['v']*1000),'w':int((euler2['w'])*1000)})
    poss.append({'x':int(0),'y':int(0),'z':int(0),'u':int(0),'v':int(0),'w':int(0)})
    for i in range(0,len(poss)):
        # 跳过全零的占位符位置
        if poss[i]['x'] == 0 and poss[i]['y'] == 0 and poss[i]['z'] == 0:
            continue
        # poss[0]是关节坐标过渡点(非笛卡尔位姿),其合法性已由get_dynamic_transition_poss0
        # 内部的inverse_solution保证,此处不能用CheckLimit做笛卡尔逆解校验,否则会误报超限
        if i == 0:
            continue
        success = CheckLimit(poss[i], "MouldTurnoverAction")
        if not success:
            return False
    links = config.setLinks.links_action8(poss) 
    return links

def IdentificationCmd1(links,typeID):
    links.append({'State':True, 'typeID': typeID})
    return links

def IdentificationCmd2(links,typeID,direction):
    links.append({'State':True, 'typeID': typeID, 'dir': direction}) 
    return links

def IdentificationCmd3(links,typeID,length,width,carton_dir=0):
    links.append({'State':True, 'typeID': typeID,'length': length, 'width': width, 'carton_dir': carton_dir})
    return links

def IdentificationCmd4(links,typeID,ID,length):
    links.append({'State':True, 'typeID': typeID,'ID': ID, 'width': length})
    return links


"""
vector_line_left 左侧坐标集
vector_line_right 右侧坐标集
函数名：切缝坐标计算  
"""
def SlitCoordinate(vector_line_left,vector_line_right):
    line_left_x = np.array(vector_line_left)[:,0]
    line_left_y = np.array(vector_line_left)[:,1]
    line_left_z = np.array(vector_line_left)[:,2]

    line_right_x = np.array(vector_line_right)[:,0]
    line_right_y = np.array(vector_line_right)[:,1]
    line_right_z = np.array(vector_line_right)[:,2]

    res1 = stats.linregress(line_left_x, line_left_y)
    res2 = stats.linregress(line_right_x, line_right_y)

    ystar = res1.slope*line_left_x[8]+res1.intercept
    yend = res2.slope*line_right_x[12]+res2.intercept
    slope =  (yend - ystar)/(line_right_x[12]-line_left_x[8])
    intercept = ystar - slope*line_left_x[8]

    posleft = []
    posright = []
    pos = []

    for  i in range(0,len(line_left_x)):
        y2 = slope*line_left_x[i]+intercept
        posleft.append(np.array([line_left_x[i],y2,line_left_z[i]]))
        pos.append(np.array([line_left_x[i],y2,line_left_z[i]]))
    for  i in range(0,len(line_right_x)):
        y2 = slope*line_right_x[i]+intercept
        posright.append(np.array([line_right_x[i],y2,line_right_z[i]]))
        pos.append(np.array([line_right_x[i],y2,line_right_z[i]]))
        
    #merged_array = np.concatenate((array1, array2))
    pos = np.array(pos)
    idex=np.lexsort([pos[:,0]])
    sorted_data = pos[idex, :]

    #z值拟合: 相邻点z差值限制在±3mm内, 超出则修正到上一点±3mm, 避免刀尖上下起伏波动过大
    max_dz = 3.0
    z_clamp_count = 0
    for i in range(1,len(sorted_data)):
        dz = sorted_data[i][2] - sorted_data[i-1][2]
        if dz > max_dz:
            sorted_data[i][2] = sorted_data[i-1][2] + max_dz
            z_clamp_count += 1
        elif dz < -max_dz:
            sorted_data[i][2] = sorted_data[i-1][2] - max_dz
            z_clamp_count += 1
    config.log.logger.info(f"切缝坐标z值拟合(相邻差限制±{max_dz}mm): 共{len(sorted_data)}点, 修正{z_clamp_count}点")
    #A = 1
    #last_names = data[:, 1]
    return sorted_data.tolist()
"""
函数名：SCARAMain()  
机械臂线程
"""
def SCARAMain():
    config.scaraStart()
    config.scara.start()
    config.manageConn.start()#oooooooooooooooooooooooooooooooooooooooo
    a = RobotData()
    rcs = RCSServer(a,host='0.0.0.0', port=23311)
    rcs.start()
    rcs2 = RCSServer(a,host='0.0.0.0', port=23310)
    rcs2.start() 
    time.sleep(1)
    pos_mren = []
    poss = []
    a = 0
    cs1_offline_waited = False   # CS1 测试中相机掉线等待标志(掉线只等待恢复, 不终止任务)
    destack_no_carton_count = 0  # 拆垛托盘判定: 连续"该位置无纸箱"次数(连续6次报警1004)
    no_carton_at_pos = False     # action2本次是否判定为无纸箱(由action21累计)
    pallet_recog_fail_count = 0  # 放置托盘识别连续失败次数(原地重发, 3次报警1003)
    pallet_recognized_task = False     # 本任务是否已完成放置托盘+放置位识别(每任务只在动作开始时识别一次)
    pallet_cycle_from_action1 = False  # 本次托盘识别是否由action1发起(用于164后回到action1继续看箱)
    # 相机偏移(世界坐标换算): 动作1->160->161->163->164会在首次动作2之前用到, 先给默认标定值,
    # 后续action2/18仍会按各自流程重新赋值
    vector1 = np.array([-84.233, 33.591, 455.752])   # 相机偏移 2026-10-07

    # ==================== 报警系统（移植自机械臂报警系统移植设计文档 V2.0）====================
    def _add_alarm(level, code, desc, describe="", method="", reason=""):
        """添加报警信息，同步到 RCS"""
        rcs.add_alarm(level, code, desc, describe, method, reason)
        rcs2.add_alarm(level, code, desc, describe, method, reason)
        config.log.logger.warning(f"[Alarm] [{level}] {code} - {desc}")

    def _clear_alarm(code):
        """清除指定报警码"""
        rcs.clear_alarm(code)
        rcs2.clear_alarm(code)

    def _set_task_error(ret_code, err_msg):
        """设置任务异常状态"""
        for server in (rcs, rcs2):
            server.ret_code = ret_code
            server.task_error_msg = err_msg
            server.act_status = 5
            server.arm_status = 2
            rcs.CurrentStatus = "Idle"
        config.log.logger.error(f"Task error: ret_code={ret_code}, err_msg={err_msg}")

    def _set_task_success():
        """设置任务成功状态"""
        for server in (rcs, rcs2):
            server.ret_code = 0
            server.task_error_msg = ""
            rcs.CurrentStatus = "Idle"
        config.log.logger.info("Task success")

    def _reset_device_error(code):
        """设备恢复后清除对应错误状态"""
        for server in (rcs, rcs2):
            if server.ret_code == code:
                server.ret_code = 0
                server.task_error_msg = ""

    # ==================== CS1/CS2/CS3/CS4 重复性测试 ====================
    def _cs_test_active():
        """是否为CS测试模式(CS1/CS2/CS3/CS4): 这些模式下设备掉线只等待恢复, 不终止任务"""
        return bool(getattr(config, 'cs1_mode', False) or getattr(config, 'cs23_mode', '') or getattr(config, 'cs4_mode', False)
                    or getattr(config, 'cs5_mode', False) or getattr(config, 'cs6_mode', False))

    def _cs_mode_begin(mode):
        """按任务名初始化对应测试模式的参数(组数/每组次数/扰动幅度/容差)"""
        if mode == 'CS1':
            config.cs1_mode = True
            config.cs1_round = 0
            config.cs1_group_size = 10                      # 每组固定10次
            groups = int(getattr(config, 'CS1_TEST_GROUP', 1))
            config.cs1_total_rounds = max(groups, 1) * config.cs1_group_size
            config.cs1_perturb_mm = float(getattr(config, 'CS1_PERTURB_MM', 20))
            config.cs1_tol_x = float(getattr(config, 'CS1_TOL_X', 20))
            config.cs1_tol_y = float(getattr(config, 'CS1_TOL_Y', 3))
            config.cs1_tol_z = float(getattr(config, 'CS1_TOL_Z', 4))
            config.cs1_trim_count = max(int(getattr(config, 'CS1_TRIM_COUNT', 5)), 0)  # 去极值点数(每轴最大/最小各去N点)
            config.cs1_seam_points = None                   # 中缝点(首轮保存, 后续每轮还原, 保证基准一致)
            config.cs1_seam_ident_point = None              # 中缝识别点(动作3的vector5, 会被动作4覆盖, 需单独保存)
            config.cs1_baseline = None                      # 首次成功采集的轨迹(全局比较基准, 该次识别点不扰动)
            config.cs1_error_rounds = 0                     # 中缝错误次数
            config.cs1_invalid_rounds = 0                   # 无效次数(点数不足/计算异常)
            config.cs1_exceed_axis = {'x': 0, 'y': 0, 'z': 0}  # 各轴平均偏差超差的次数(按轮次累计)
            config.log.logger.info(f"CS1 测试初始化: 组数={groups}, 每组={config.cs1_group_size}次, 总次数={config.cs1_total_rounds}, "
                                   f"识别点扰动=±{config.cs1_perturb_mm}mm; "
                                   f"第1次用正常(不扰动)数据采集基准轨迹, 之后所有次数都与该基准比较; "
                                   f"判据=每轴去掉最大/最小各{config.cs1_trim_count}点后取平均偏差, 限值 x<={config.cs1_tol_x}/y<={config.cs1_tol_y}/z<={config.cs1_tol_z}mm")
        elif mode in ('CS2', 'CS3'):
            config.cs23_mode = mode
            config.cs23_round = 0
            config.cs23_group_size = 10                      # 每组固定10次
            groups = int(getattr(config, 'CS23_TEST_GROUP', 1))
            config.cs23_total = max(groups, 1) * config.cs23_group_size
            config.cs23_perturb_mm = float(getattr(config, 'CS23_PERTURB_MM', 20))
            config.cs23_error_rounds = 0
            config.cs23_base_pose = None   # CS3: 未扰动的识别位基准(每轮都从它重新扰动, 避免逐轮累积漂移)
            expect = "(1,1,0,0)" if mode == 'CS2' else "(1,1,1,1)"
            config.log.logger.info(f"{mode} 测试初始化: 组数={groups}, 每组={config.cs23_group_size}次, 总次数={config.cs23_total}; "
                                   f"第1次翻页识别位不扰动, 之后每次 x/y/z 各 ±{config.cs23_perturb_mm}mm; "
                                   f"期望 notice1..4={expect}(不符即记该次错误), 循环识别不执行后续翻页")
        elif mode == 'CS4':
            config.cs4_mode = True
            config.cs4_group_size = 10                       # 每组固定10次遍历
            groups = int(getattr(config, 'CS4_TEST_GROUP', 1))
            config.cs4_total = max(groups, 1) * config.cs4_group_size
            config.cs4_perturb_xy = float(getattr(config, 'CS4_PERTURB_XY', 10))
            config.cs4_perturb_z = float(getattr(config, 'CS4_PERTURB_Z', 5))
            config.cs4_tol = float(getattr(config, 'CS4_TOL_MM', 10))
            config.cs4_round = 1                             # 遍历次数(第1次为基准遍历, 识别位不扰动)
            config.cs4_idx = 0
            config.cs4_spindles = []                         # 本箱纱锭列表(全局识别结果, 进入测试时冻结)
            config.cs4_refs = []                             # 每个纱锭的抓取值基准(第1次遍历采集)
            config.cs4_pass_err = 0                          # 本次遍历超差的纱锭数
            config.cs4_test_count = 0                        # 测试次数(每锭每次计1次)
            config.cs4_error_count = 0                       # 抓取值超差次数
            config.log.logger.info(f"CS4 测试初始化: 组数={groups}, 每组={config.cs4_group_size}次遍历(1次=遍历本箱所有纱锭), "
                                   f"总遍历={config.cs4_total}; 第1次遍历识别位不扰动(采集每锭抓取值基准), "
                                   f"之后 x/y±{config.cs4_perturb_xy}mm z±{config.cs4_perturb_z}mm; 抓取值容差={config.cs4_tol}mm; 不执行抓取")
        elif mode in ('CS5', 'CS6'):
            config.cs56_mode = mode
            if mode == 'CS5':
                config.cs5_mode = True
            else:
                config.cs6_mode = True
            config.cs56_group_size = 10                      # 每组固定10次
            groups = int(getattr(config, 'CS56_TEST_GROUP', 1))
            config.cs56_perturb_mm = float(getattr(config, 'CS56_PERTURB_MM', 20))
            config.cs56_tol = float(getattr(config, 'CS56_TOL_MM', 20))
            config.cs56_round = 0
            config.cs56_error = 0
            config.cs56_invalid = 0
            config.cs6_ref = None      # CS6: 首次(不扰动)识别的放置位基准
            if mode == 'CS5':
                # 位置列表(左右,层): 每位置各跑 组数*10 次, 跑完自动切下一个位置
                positions = []
                for item in str(getattr(config, 'CS5_CARTON_LIST', '')).replace('，', ',').split(';'):
                    item = item.strip()
                    if not item:
                        continue
                    parts = item.split(',')
                    if len(parts) != 2:
                        config.log.logger.warning(f"CS5 位置列表项格式错误(应为 左右,层): '{item}', 已跳过")
                        continue
                    try:
                        d, h = int(parts[0].strip()), int(parts[1].strip())
                    except ValueError:
                        config.log.logger.warning(f"CS5 位置列表项不是整数: '{item}', 已跳过")
                        continue
                    if d in (0, 1) and h in (0, 1, 2):
                        positions.append((d, h))
                    else:
                        config.log.logger.warning(f"CS5 位置列表项超出范围(左右0/1, 层0/1/2): '{item}', 已跳过")
                if not positions:
                    positions = [(0, 2), (1, 2), (0, 1), (1, 1), (0, 0), (1, 0)]
                    config.log.logger.warning(f"CS5 位置列表为空或全部无效, 使用默认位置列表={positions}")
                config.cs5_positions = positions
                config.cs5_pos_idx = 0
                config.cs5_per_pos = max(groups, 1) * config.cs56_group_size   # 每个位置的识别次数(含首次不扰动基准)
                config.cs56_total = len(positions) * config.cs5_per_pos
                config.cs5_pos_round = 0                 # 当前位置已完成的识别次数
                config.cs5_base_retry = 0                # 基准样本重拍次数
                config.cs5_ref = None                    # 当前位置的角点/长宽基准
                config.cs5_stage = 'first'               # 'first'=下一步是首次看箱; 'second'=第二识别中心识别
                config.cs5_center_base = None            # 第二识别中心基准(未扰动的 vector4)
                config.cs5_ident_pose = None             # 本次第二识别实际使用的相机位姿
                config.cs5_euler = None                  # 第二识别使用的姿态
                config.log.logger.info(f"CS5 测试初始化(看纸箱重复性): 位置列表={positions}(共{len(positions)}个), "
                                       f"每位置{config.cs5_per_pos}次(每组{config.cs56_group_size}次x{max(groups,1)}组), 总次数={config.cs56_total}; "
                                       f"每位置: 首次看箱1次(不扰动) -> 算出第二识别中心 -> 中心 x/y/z 各 ±{config.cs56_perturb_mm}mm 循环识别; "
                                       f"第1次(不扰动)作该位置基准, 容差={config.cs56_tol}mm; 不进入后续切缝动作")
            else:
                config.cs56_total = max(groups, 1) * config.cs56_group_size
                config.log.logger.info(f"CS6 测试初始化(看纱锭放置位重复性): 组数={groups}, 每组={config.cs56_group_size}次, 总次数={config.cs56_total}; "
                                       f"第1次托盘识别位不扰动(采集放置位基准), 之后每次托盘识别位 x/y/z 各 ±{config.cs56_perturb_mm}mm "
                                       f"(放置位识别位不扰动); 放置位个数需一致且坐标偏差<={config.cs56_tol}mm; 只循环识别并统计, 不执行后续动作")

    def _cs_task_begin(project, mode):
        """CS1/CS2/CS3/CS4 测试任务: 上报状态/匹配物料/初始化测试参数"""
        act_parameter = project.get('act_parameter', {})
        # 测试任务不走取纱放纱流程, 但 action 133 会读 endAddress 生成放置位; 缺失时补占位避免异常
        if not act_parameter.get('endAddress'):
            act_parameter['endAddress'] = [{'location': 'R13', 'count': 0}]
            config.log.logger.warning(f"{mode} 任务参数缺少 endAddress, 使用默认 R13 占位")
        if not act_parameter.get('startAddress'):
            act_parameter['startAddress'] = [{'location': 'R13', 'count': 0}]
        rcs2.act_parameter = act_parameter
        rcs2.act_id = rcs.act_id
        rcs2.act_name = rcs.act_name
        count = act_parameter.get('count', 1)
        rcs2.progress = str(0) + "/" + str(count)
        rcs2.act_status = 2
        rcs2.arm_status = 1
        rcs.progress = str(0) + "/" + str(count)
        rcs.act_status = 2
        rcs.arm_status = 1
        rcs.cc = 0
        rcs2.cc = rcs.cc
        rcs2.stateList1 = rcs.stateList1
        rcs2.stateList2 = rcs.stateList2
        materialID = act_parameter.get('materialID', '')
        config.carton_numder = MatchCartonByMaterial(materialID)
        config.log.logger.info(f"{mode} 测试任务 - 物料ID: {materialID}, 匹配纸箱类型: {config.carton_numder}")
        _cs_mode_begin(mode)

    def _check_devices_before_task():
        """任务前检查设备状态（相机+机械臂）"""
        if config.camera_offline:
            _add_alarm("error", "1009", "相机掉线")
            return False, 1009, "Camera offline"
        if hasattr(config, 'scara') and config.scara and config.scara.sendPaused:
            _add_alarm("error", "1011", "机械臂掉线")
            return False, 1011, "Arm disconnected"
        return True, 0, ""

    def _device_heartbeat_check():
        """设备心跳检测线程，每5秒轮询一次（无PLC，只检查相机和机械臂）"""
        camera_was_offline = False
        arm_was_offline = False
        while True:
            try:
                time.sleep(5)
                # 检查相机（config.camera_offline 由 ManagementConnect 线程维护）
                if config.camera_offline:
                    if not camera_was_offline:
                        _add_alarm("error", "1009", "相机掉线",
                                   describe="视觉系统连接断开",
                                   method="检查相机电源和视觉软件",
                                   reason="相机断电或视觉软件崩溃")
                    camera_was_offline = True
                else:
                    if camera_was_offline:
                        config.log.logger.info("Camera connection restored")
                        camera_was_offline = False
                        _reset_device_error(1009)
                    _clear_alarm("1009")
                # 检查机械臂（sendPaused=True 表示连接断开）
                if hasattr(config, 'scara') and config.scara:
                    if config.scara.sendPaused:
                        if not arm_was_offline:
                            _add_alarm("error", "1011", "机械臂掉线",
                                       describe="SCARA 机械臂连接断开",
                                       method="检查机械臂电源和网线",
                                       reason="机械臂断电或网络断开")
                        arm_was_offline = True
                    else:
                        if arm_was_offline:
                            config.log.logger.info("Arm connection restored")
                            arm_was_offline = False
                            _reset_device_error(1011)
                        _clear_alarm("1011")
            except Exception as e:
                config.log.logger.error(f"Heartbeat check error: {e}")

    # 启动设备心跳检测线程
    heartbeat_thread = threading.Thread(target=_device_heartbeat_check, daemon=True, name="DeviceHeartbeat")
    heartbeat_thread.start()
    config.log.logger.info("Device heartbeat check thread started")
    current_time = datetime.now()
    #config.database.insert(str(current_time),1,1,2,3,4,5,6)
    #pos_mren = StarStartUpPreparation()
    while True:
        if a == 0:
            project = rcs.business_queue.get()
             # 任务前检查设备状态，掉线则拒绝任务并等待恢复
            ok, err_code, err_msg = _check_devices_before_task()
            if not ok:
                _set_task_error(err_code, err_msg)
                config.log.logger.warning(f"Device offline, task rejected: {err_msg}")
                while True:
                    time.sleep(3)
                    ok2, _, _ = _check_devices_before_task()
                    if ok2:
                        _set_task_success()
                        config.log.logger.info("Device recovered, ready for new task")
                        break
                continue
            if project['act_name'] == 'HFGN':
                run_hfgn(rcs, rcs2)
                continue
            if project['act_name'] in ('CS1', 'CS2', 'CS3', 'CS4', 'CS5', 'CS6'):
                # 测试任务: 走初始化(action 0)后按当前状态进入动作链
                _cs_task_begin(project, project['act_name'])
                config.action = 0
                break
            rcs2.act_parameter = project['act_parameter']
            print(rcs2.act_parameter)
            rcs2.act_id = rcs.act_id
            rcs2.act_name = rcs.act_name
            print(project)
            if project['act_name'] == 'CXQS':
                rcs2.act_parameter = rcs.act_parameter
                rcs2.act_id = rcs.act_id
                rcs2.act_name = rcs.act_name
                stateList3 = project['act_parameter']['startAddress'][0]['count']
                stateList4 = project['act_parameter']['endAddress'][0]['count']
                rcs2.act_parameter = rcs.act_parameter
                rcs2.progress = str(0) + "/" + str(project['act_parameter']['count'])
                rcs2.act_status = 2
                rcs2.arm_status = 1
                rcs.progress = str(0) + "/" + str(project['act_parameter']['count'])
                rcs.act_status = 2
                rcs.arm_status = 1
                rcs.cc = 0
                rcs2.cc = rcs.cc
                rcs2.stateList1 = rcs.stateList1
                rcs2.stateList2 = rcs.stateList2
                materialID = project['act_parameter']['materialID']
                config.carton_numder = MatchCartonByMaterial(materialID)
                config.log.logger.info(f"物料ID: {materialID}, 匹配纸箱类型: {config.carton_numder}")
                
                break
    while True:
        current_time = datetime.now()
        #config.links =[]#-------------------------------------------------

        if (config.camera_offline or (hasattr(config, 'scara') and config.scara and config.scara.sendPaused)) and config.action not in [0, 1000, 1001]:
            device = "Camera" if config.camera_offline else "Arm"
            device_cn = "相机" if config.camera_offline else "机械臂"
            err_code = 1009 if config.camera_offline else 1011
            if config.camera_offline and _cs_test_active():
                # CS测试任务不允许因相机掉线而终止: 原地等待相机恢复, 恢复后接着当前动作继续测试
                if not cs1_offline_waited:
                    cs1_offline_waited = True
                    config.log.logger.warning(f"CS测试中{device_cn}掉线: 任务不结束, 等待恢复后继续测试(当前 action={config.action})")
                    _add_alarm("error", str(err_code), f"{device_cn}掉线",
                               describe=f"CS测试过程中{device_cn}掉线",
                               method=f"检查{device_cn}连接",
                               reason=f"{device_cn}断电或网络断开")
                time.sleep(1)
                continue
            cs1_offline_waited = False
            config.log.logger.error(f"{device_cn}掉线, 任务终止!")
            _add_alarm("error", str(err_code), f"{device_cn}掉线",
                       describe=f"任务执行过程中{device_cn}连接断开",
                       method=f"检查{device_cn}连接",
                       reason=f"{device_cn}断电或网络断开")
            _set_task_error(err_code, f"{device} offline")
            config.action = 1001
            continue
        if cs1_offline_waited:
            # CS测试: 相机已恢复, 清除等待标志并接着测试(视觉链路会自动重试, 无需重新下发)
            cs1_offline_waited = False
            config.log.logger.info("CS测试: 相机已恢复, 继续测试")
        
        if config.action == 0: 
            if getStep() == False: 
                
                carton_dir = 0  #0是开左侧箱，1是开右侧箱
                carton_height = 2 #0表示第一层，1表示第二层......
                destack_no_carton_count = 0   # 拆垛托盘连续无箱计数
                no_carton_at_pos = False
                pallet_recog_fail_count = 0   # 放置托盘识别连续失败计数
                pallet_recognized_task = False     # 新任务重新在动作开始时识别放置托盘
                pallet_cycle_from_action1 = False
                # CS5 测试: 起始"左右+层"取位置列表的第一项(后续由 CS5Advance 自动切换)
                if getattr(config, 'cs5_mode', False) and getattr(config, 'cs5_positions', None):
                    carton_dir, carton_height = config.cs5_positions[0]
                    config.log.logger.info(f"CS5 测试起始位置: carton_dir={carton_dir}, carton_height={carton_height}(层{carton_height+1})")
                count = 0
                carton0 = 0 #表示当前放空纸箱的托盘上一共有几个纸箱
                config.wait_hsbywc = False  # 回收托盘是否已满，等待搬运完成信号(HSBYWC)
                rcs.hsbywc_received = False
                sdgs = 0 #表示托盘上一共有几个纱锭
                zxgs = 0
                cartonCount = 0
                after_place = False
                pallet_stack_checked = False  # 来源托盘物料校验标志(每托盘判断一次)
                saved_ident_pose = [None, None]  # 二次识别缓存 x/y/w: [0]=左侧(carton_dir=0), [1]=右侧(carton_dir=1)
                #config.links = []
                #config.links.append({'State':True, 'typeID': 16,'length': 574, 'width': 381,'type1': 1,'rule':0})
                if getattr(config, 'cs1_mode', False):
                    config.log.logger.info(f"CS1 测试: 状态初始化完成(carton_dir={carton_dir}, carton_height={carton_height}), 进入动作链执行切缝重复性测试")
                config.action = 133

        if config.action == 133:
            if getStep() == False:  
                # CS5 测试: 起始"左右+层"取位置列表第一项(该入口不经过 action 0)
                if getattr(config, 'cs5_mode', False) and getattr(config, 'cs5_positions', None):
                    carton_dir, carton_height = config.cs5_positions[0]
                    config.log.logger.info(f"CS5 测试起始位置(action133入口): carton_dir={carton_dir}, "
                                           f"carton_height={carton_height}(层{carton_height+1})")
                #config.rcs.sender = "UNB"
                #project = config.rcs.unpackingSpoolQueue.get()
                #print(project)
                #project = {'sender': 'RCS', 'senderID': '1#', 'recipient': 'UNB', 'recipientID': '1#', 'type': 'taskStart', 'typeID': '1', 'number': '202511180050378', 'task': {'TaskType': 0, 'MaterialID': 'PA640D/34FFDDTY(黑纱）', 'count': 12, 'startAddress': [...], 'endAddress': [...], 'palletInformation': [...]}, 'sendTime': '2025-11-18 20:45:31'}
                #project = {'sender': 'RCS', 'senderID': '1#', 'recipient': 'UNB', 'recipientID': '1#', 'type': 'taskStart', 'typeID': '1', 'number': '202511180050383', 'task': {'TaskType': 0, 'MaterialID': 'PA640D/34FFDDTY(黑纱）', 'count': 12, 'startAddress': [{'location': 'R06', 'type': None, 'fuction': None, 'buffList': []}], 'endAddress': [{'location': 'R13', 'type': None, 'fuction': None, 'buffList': []}], 'palletInformation': []}, 'sendTime': '2025-11-18 21:06:04'}
                StarStartUpPreparation()
                # 若回初始点超限导致任务失败，跳过后续初始化，直接进入1001失败分支
                if config.action == 1001:
                    continue
                # carton_numder = 10#7 #纸箱类型的编号，1.83/72 百宏 2.55/72 百宏 3.44/36 鑫森 4.22/24 鑫森(环保纱) 5. 33/36 百宏 7.22/24 鑫森
                frequency = 0
                
                #config.vectorA = np.array([[ 1.007,  0.018,  0.018],  [-0.017,  1.011,  0.012], [-0.015, -0.012,  1.021]])
                # config.vectorA = np.array([[ 1.001,0.017,0.02 ],[-0.017,1.01 ,0.01 ],[-0.013,0,1.018]])
                #gui6.2
                # 2026-09-24 全局标定更新: 原始矩阵[[0.0095,-0.0545,1.0164],[-1.0028,0.0174,0.0074],[-0.0189,-1.0098,-0.0281]]经轴置换(raw@Pᵀ)后使用
                # config.vectorA = np.array([[ 1.001,0.017,0.02 ],[-0.017,1.01 ,0.01 ],[-0.013,0,1.018]])  #旧标定
                # config.vectorA = np.array([[ 1.0164,-0.0095, 0.0545 ],[ 0.0074,1.0028 ,-0.0174 ],[-0.0281, 0.0189,1.0098]])
                # # 2026-09-27 全局标定(重新标定): 相机坐标系->工具坐标系旋转矩阵(视觉原始坐标, 不再做xy互换/取负)
                # 2026-10-07: 单一组(回退用)更新为 w=+90 锚点标定值
                # 旧值: np.array([[ 0.0057, -0.0400,  1.0088],[-1.0063,  0.0302,  0.0089],[-0.0186, -1.0127, -0.0306]])
                config.vectorA = np.array([[-0.0010, -0.0239,  1.0131],
                                           [-1.0149,  0.0190, -0.0020],
                                           [-0.0138, -1.0119, -0.0184]])
                # 旧值: np.array([[ 0.0095, -0.0545,  1.0164],
                #                 [-1.0028,  0.0174,  0.0074],
                #                 [-0.0189, -1.0098, -0.0281]])
                # config.vectorA = np.array([[1.0098, 0.0189, 0.0281], [-0.0174, 1.0028, -0.0074], [-0.0545, 0.0095, 1.0164]])#尝试


                # config.vectorA = np.array([[  0.0095,  -0.0545,  1.0164],[-1.0028,   0.0174,   0.0074],[ -0.0189, -1.0098,  -0.0281]]) #wu2,3,1排序(与上方重复,已注释)
                # config.vectorA = np.array([[  0.0095,  -0.0545,  1.0164],[-1.0028,   0.0174,   0.0074],[ -0.0189, -1.0098,  -0.0281]]) #wu2,3,1排序
                #config.vectorA = config.vectorA*(-982)/config.POS_barcode['z']
                pos_mren = []
                cartonCount = 0
                config.spindle_id,config.spindle_od,Hight,Longsidecoe,Shortsidecoe,order,rule,real_spindle_count,surface_gap,put_remove_index_left,put_remove_index_right,placement_width_mm,placement_left_height_mm,placement_right_height_mm,placement_add_d_mm,placement_center_x_mm,placement_center_y_mm,config.full_pallet_region,config.full_pallet_remove,box_len,box_wid = GetParameter(config.carton_numder)
                config.surface_gap = surface_gap  # 纱锭与纸皮表面间距(mm)，供纱锭夹取偏移 vector12 使用
                config.placement_width_mm = placement_width_mm
                config.placement_left_height_mm = placement_left_height_mm
                config.placement_right_height_mm = placement_right_height_mm
                config.placement_add_d_mm = placement_add_d_mm
                config.placement_center_x_mm = placement_center_x_mm
                config.placement_center_y_mm = placement_center_y_mm
                config.circles_identify_count = 0  # 重置识别次数
                config.spindlesCnt = real_spindle_count  # 设置期望纱锭数量
                sdgs = 0
                sdgs1 = project['act_parameter']['count']
                A = project['act_parameter']['count']
                config.log.logger.info(f"从纸箱类型{config.carton_numder}获取真实纱锭个数: {real_spindle_count}")
                sdgs2 = 0
                zxgs = 0
                cartonCount = 0
                putPos_count = 0
                pallet_stack_checked = False  # 新任务重新做一次来源托盘物料校验
                destack_no_carton_count = 0   # 新任务重置拆垛托盘无箱计数
                no_carton_at_pos = False
                pallet_recog_fail_count = 0   # 新任务重置放置托盘识别失败计数
                pallet_recognized_task = False     # 新任务重新在动作开始时识别放置托盘
                pallet_cycle_from_action1 = False
                
                if project['act_parameter']['endAddress'][0]['location'] == "R07":
                    pos_mren.append(np.array([350,-850,183]))
                    pos_mren.append(np.array([100,-850,183]))
                    pos_mren.append(np.array([-150,-850,183]))
                    pos_mren.append(np.array([-400,-850,183]))
                    pos_mren.append(np.array([350,-1100,183]))
                    pos_mren.append(np.array([100,-1100,183]))
                    pos_mren.append(np.array([-150,-1100,183]))
                    pos_mren.append(np.array([-400,-1100,183]))
                    pos_mren.append(np.array([350,-1350,183]))
                    pos_mren.append(np.array([100,-1350,183]))
                    pos_mren.append(np.array([-150,-1350,183]))
                    pos_mren.append(np.array([-400,-1350,183]))
                    config.action = 1
                if project['act_parameter']['endAddress'][0]['location'] == "R13":
                    pos_mren.append(np.array([350,850,195]))
                    pos_mren.append(np.array([100,850,195]))
                    pos_mren.append(np.array([-150,850,195]))
                    pos_mren.append(np.array([-400,850,195]))
                    pos_mren.append(np.array([350,1100,195]))
                    pos_mren.append(np.array([100,1100,195]))
                    pos_mren.append(np.array([-150,1100,195]))
                    pos_mren.append(np.array([-400,1100,195]))
                    pos_mren.append(np.array([350,1350,195]))
                    pos_mren.append(np.array([100,1350,195]))
                    pos_mren.append(np.array([-150,1350,195]))
                    pos_mren.append(np.array([-400,1350,195]))
                # if config.POS_barcode['z']< -965 and config.POS_barcode['z']>-995 and config.POS_barcode['x']< -184 and config.POS_barcode['x']>-214 and config.POS_barcode['y']< -17 and config.POS_barcode['y']>-37:
                if config.POS_barcode['z']< -1042 and config.POS_barcode['z']>-1062 and config.POS_barcode['x']< -190 and config.POS_barcode['x']>-210 and config.POS_barcode['y']< -25 and config.POS_barcode['y']>-45:
                    config.action = 1
                    # config.action = 160
                    # config.vectorA = config.vectorA*(-982)/config.POS_barcode['z']
                    config.vectorA = config.vectorA #*(-1056)/config.POS_barcode['z']
                else: 
                    config.action = 999999
                    config.log.logger.info("标定二维码识别,不符合自检数据，需要重新标定")

        if config.action == 1:
            if getStep() == False: 
                # CS6 测试(看纱锭放置位重复性): 不需要看纸箱, 流程进到这里直接转到托盘识别
                if getattr(config, 'cs6_mode', False):
                    config.log.logger.info("CS6 测试: 跳过看纸箱, 转到托盘识别(action 160)")
                    config.action = 160
                    continue

                # 任务内第一次动作开始前, 先识别放置托盘与左右放置位(160->161->163->164),
                # 164完成后回到动作1继续看纸箱; 本任务后续不再重复识别托盘
                if (not pallet_recognized_task) and (not _cs_test_active()):
                    pallet_cycle_from_action1 = True
                    config.log.logger.info("动作开始: 先识别放置托盘, 转到 action 160")
                    config.action = 160
                    continue

                if carton_dir == 0:
                   vector0 = np.array([1312,100,700])

                   euler0 = { 'u':0, 'v':90, 'w':90 }
                   euler0_0 = { 'u':0, 'v':90, 'w':90 }
                if carton_dir == 1:

                   vector0 = np.array([1312,0,700])
                   euler0 = { 'u':0, 'v':90, 'w':-90 }
                   euler0_0 = { 'u':0, 'v':90, 'w':-90 }
                # carton_height1 = carton_height
                # if carton_height1 == 2:
                #     carton_height1 = 1
                # 看纸箱定位: 首次(第三层)用固定值做二次识别, 之后复用上次二次识别的x/y/w(左右分开缓存); z仍按层高计算
                # 只改 euler0['w']; euler0_0 保持标称±90 不变(供 derW=euler1.w-euler0_0.w 使用)
                if saved_ident_pose[carton_dir] is not None:
                    vector0[0] = saved_ident_pose[carton_dir][0]
                    vector0[1] = saved_ident_pose[carton_dir][1]
                    euler0['w'] = saved_ident_pose[carton_dir][2]
                    config.log.logger.info(f"看纸箱定位: 使用二次识别缓存 x/y/w={saved_ident_pose[carton_dir]}(euler0_0.w={euler0_0['w']}), carton_dir={carton_dir}, carton_height={carton_height}")
                vector0[2] = vector0[2] + Hight*carton_height
                # CS5 测试(看纸箱重复性): 本步首次看箱位姿不扰动; ±扰动在"第二识别中心"(action 2 算出的 vector4)上做
                if getattr(config, 'cs5_mode', False):
                    config.log.logger.info(f"CS5 位置{config.cs5_pos_idx+1}/{len(config.cs5_positions)} 首次看箱(carton_dir={carton_dir}, "
                                           f"carton_height={carton_height}, 层{carton_height+1}): 识别位={vector0}, euler0={euler0}")
                if after_place:
                    guodudian = 1150  # 放置纸箱后过渡点必须用1150，避免压到下层纸箱
                    after_place = False
                else:
                    
                    if vector0[2] >1150:
                        guodudian = 1150
                    else:
                        guodudian = vector0[2].copy()
                links = IdentificationAction1(vector0,euler0,guodudian) 
                # links = IdentificationAction1(vector0,euler0,1150) 
                config.links = IdentificationCmd1(links,9) #
                
                # config.action = 20
                config.action = 2
                config.box = []
                
        if config.action == 2:#再次识别纸箱
            if getStep() == False: 
                if len(config.box) >0:
                    skip_second_look = False  # 是否跳过第二次看箱(默认否)
                    angle = math.atan2((config.box[1]['x']-config.box[2]['x']),(config.box[2]['y']-config.box[1]['y']))/math.pi*180
                    #gui6.2
                    # vector1 = np.array([-132.465,  37.636,  463.242])#相机偏移 旧标定
                    # vector1 = np.array([-79.663,  30.927,  456.728])#相机偏移 2026-09-27重新标定
                    # vector1 = np.array([-79.663,  30.927,  461.2])#相机偏移 2026-09-27重新标定
                    # 2026-10-07: 单一组(回退用)更新为 w=+90 锚点值; 旧值[-79.663, 30.927, 458.7]
                    vector1 = np.array([-84.233,  33.591,  455.752])#相机偏移 2026-10-07
                    # 旧值: np.array([-135.503,  37.12,  474.793])
                    # CS5 测试(看纸箱重复性): 每个"左右+层"位置先做1次首次看箱(动作1, 不扰动) -> 用它算出第二识别中心 ->
                    # 在第二识别中心上做 x/y/z ±CS56_PERTURB_MM 扰动循环识别; 第1次(不扰动)作该位置基准
                    # 判定: 用本次实际识别位姿+视觉点算 vector40..43 与 Lenth/Width, 与基准比较;
                    # 不做二次看箱/2048/中缝识别, 也不进入后续切缝动作
                    if getattr(config, 'cs5_mode', False):
                        cs5_tol = config.cs56_tol
                        if config.cs5_stage == 'first':
                            # ---------- 首次看箱结果: 计算第二识别中心并下发第1次(不扰动)第二识别 ----------
                            if len(config.box) < 4:
                                config.log.logger.warning(f"CS5 位置{config.cs5_pos_idx+1} 首次看箱结果无效(角点={len(config.box)}个), 重新看纸箱")
                                config.box = []
                                config.action = 1
                                continue
                            vector2 = np.array([(config.box[0]['x']+config.box[1]['x']+config.box[2]['x']+config.box[3]['x'])/4,
                                                (config.box[0]['y']+config.box[1]['y']+config.box[2]['y']+config.box[3]['y'])/4,
                                                (config.box[0]['z']+config.box[1]['z']+config.box[2]['z']+config.box[3]['z'])/4])
                            euler1 = { 'u':euler0['u'], 'v':euler0['v'], 'w':euler0['w']+angle }#0,90,90+angle
                            real_point = GetRealPoint(vector0,vector2,euler0,vector1)
                            twice_ident_point = GetTwiceIdentPoint(real_point,vector1,euler1,800)
                            twice_ident_point[2] = min(twice_ident_point[2], 1300)  # z限高
                            vector4 = copy.deepcopy(twice_ident_point)
                            x_limit = 1450 if carton_height == 2 else 1684
                            if vector4[0] > x_limit:
                                vector4[0] = x_limit
                            config.cs5_center_base = copy.deepcopy(vector4)   # 第二识别中心基准(未扰动)
                            config.cs5_euler = copy.deepcopy(euler1)
                            config.cs5_ident_pose = copy.deepcopy(vector4)
                            config.cs5_stage = 'second'
                            config.box = []
                            links = IdentificationAction1(vector4, euler1, vector4[2])
                            if links is False:
                                config.log.logger.warning(f"CS5 位置{config.cs5_pos_idx+1} 第二识别中心轨迹超限, 跳过该位置: {vector4}")
                                done = CS56Record('CS5', None, "第二识别中心轨迹超限, 无法识别")
                                config.cs5_pos_idx += 1
                                config.cs5_ref = None
                                config.cs5_pos_round = 0
                                config.cs5_base_retry = 0
                                config.cs5_stage = 'first'
                                if done or config.cs5_pos_idx >= len(config.cs5_positions):
                                    config.action = 1000
                                else:
                                    carton_dir, carton_height = config.cs5_positions[config.cs5_pos_idx]
                                    config.action = 1
                                continue
                            config.links = IdentificationCmd1(links, 9)
                            config.log.logger.info(f"CS5 位置{config.cs5_pos_idx+1}/{len(config.cs5_positions)} "
                                                   f"(carton_dir={carton_dir}, carton_height={carton_height}, 层{carton_height+1}) "
                                                   f"首次看箱完成: 箱中心世界坐标={real_point}, 第二识别中心={vector4}, euler={euler1}; "
                                                   f"开始第1次(不扰动)第二识别")
                            config.action = 2
                            continue
                        # ---------- 第二识别结果: 与基准比较, 然后扰动继续 / 切换位置 ----------
                        pose = config.cs5_ident_pose
                        eu = config.cs5_euler
                        is_baseline = (config.cs5_ref is None)
                        if len(config.box) < 4:
                            if is_baseline and getattr(config, 'cs5_base_retry', 0) < 3:
                                # 基准样本必须有效: 用同一个不扰动中心重拍(不计测试次数)
                                config.cs5_base_retry = getattr(config, 'cs5_base_retry', 0) + 1
                                config.log.logger.warning(f"CS5 位置{config.cs5_pos_idx+1} 基准第二识别无效(角点={len(config.box)}个), "
                                                          f"用不扰动中心重拍(第{config.cs5_base_retry}次): {pose}")
                                config.cs5_ident_pose = copy.deepcopy(config.cs5_center_base)
                                config.box = []
                                links = IdentificationAction1(config.cs5_center_base, eu, config.cs5_center_base[2])
                                if links is not False:
                                    config.links = IdentificationCmd1(links, 9)
                                    config.action = 2
                                    continue
                                config.log.logger.warning("CS5 基准重拍轨迹超限, 跳过该位置")
                                config.cs5_base_retry = 0
                            cs5_err = None
                            cs5_detail = f"第二识别结果无效(角点={len(config.box)}个, 识别位={pose})"
                        else:
                            v40 = GetRealPoint(pose,np.array([config.box[0]['x'],config.box[0]['y'],config.box[0]['z']]),eu,vector1)
                            v41 = GetRealPoint(pose,np.array([config.box[1]['x'],config.box[1]['y'],config.box[1]['z']]),eu,vector1)
                            v42 = GetRealPoint(pose,np.array([config.box[2]['x'],config.box[2]['y'],config.box[2]['z']]),eu,vector1)
                            v43 = GetRealPoint(pose,np.array([config.box[3]['x'],config.box[3]['y'],config.box[3]['z']]),eu,vector1)
                            vLenth = (v41 - v42 + v40 - v43)/4
                            vWidth = (v41 - v40 + v42 - v43)/4
                            Lenth = (vLenth[0]**2+vLenth[1]**2+vLenth[2]**2)**0.5
                            Width = (vWidth[0]**2+vWidth[1]**2+vWidth[2]**2)**0.5#纸箱宽度
                            config.log.logger.info(f"CS5 第{config.cs56_round+1}次 角点世界坐标: vector40={v40}, vector41={v41}, vector42={v42}, vector43={v43}, "
                                                   f"Lenth={Lenth:.2f}, Width={Width:.2f}; 识别位={pose}, euler={eu}")
                            if is_baseline:
                                config.cs5_base_retry = 0
                                config.cs5_ref = {'corners': [copy.deepcopy(v40),copy.deepcopy(v41),copy.deepcopy(v42),copy.deepcopy(v43)],
                                                  'Lenth': Lenth, 'Width': Width}
                                cs5_err = None
                                cs5_detail = (f"位置{config.cs5_pos_idx+1}基准采集(第二识别中心不扰动): "
                                              f"角点={[list(np.round(c,2)) for c in (v40,v41,v42,v43)]}, Lenth={Lenth:.2f}, Width={Width:.2f}")
                            else:
                                ref_c = config.cs5_ref['corners']
                                cur_c = [v40, v41, v42, v43]
                                dmax = 0.0
                                worst_pt = 1
                                for k in range(4):
                                    d = max(abs(cur_c[k][j] - ref_c[k][j]) for j in (0,1,2)) / 1000.0
                                    if d > dmax:
                                        dmax, worst_pt = d, k + 1
                                dL = abs(Lenth - config.cs5_ref['Lenth'])
                                dW = abs(Width - config.cs5_ref['Width'])
                                cs5_err = bool(dmax > cs5_tol or dL > cs5_tol or dW > cs5_tol)
                                cs5_detail = (f"角点最大偏差={dmax:.2f}mm(第{worst_pt}点) Lenth偏差={dL:.2f}mm Width偏差={dW:.2f}mm (容差{cs5_tol}mm); "
                                              f"本次 Lenth={Lenth:.2f} Width={Width:.2f}, 基准 Lenth={config.cs5_ref['Lenth']:.2f} "
                                              f"Width={config.cs5_ref['Width']:.2f}, 识别位={pose}")
                        if CS56Record('CS5', cs5_err, cs5_detail, baseline=(is_baseline and len(config.box) >= 4)):
                            config.action = 1000
                            continue
                        nxt = CS5Advance()      # 2=已下发下一轮扰动识别; 1=切换下一个位置; 1000=结束
                        if nxt == 1:
                            carton_dir, carton_height = config.cs5_positions[config.cs5_pos_idx]
                            config.box = []
                            config.action = 1
                        else:
                            config.action = nxt
                        continue
                    vector2 = np.array([(config.box[0]['x']+config.box[1]['x']+config.box[2]['x']+config.box[3]['x'])/4,
                                    (config.box[0]['y']+config.box[1]['y']+config.box[2]['y']+config.box[3]['y'])/4,
                                    (config.box[0]['z']+config.box[1]['z']+config.box[2]['z']+config.box[3]['z'])/4])
                    euler1 = { 'u':euler0['u'], 'v':euler0['v'], 'w':euler0['w']+angle }#0,90,90+angle
                    real_point = GetRealPoint(vector0,vector2,euler0,vector1)
                    # twice_ident_point = GetTwiceIdentPoint(real_point,vector1,euler1,-vector2[2])
                    twice_ident_point = GetTwiceIdentPoint(real_point,vector1,euler1,800)
                    twice_ident_point[2] = min(twice_ident_point[2], 1300)  # z限高: 取计算值, 上限1250(原写成min(600,1250)恒等于600)
                    # x_limit = 1500 if carton_height == 2 else 1684
                    vector4 = copy.deepcopy(twice_ident_point)
                    x_limit = 1450 if carton_height == 2 else 1684
                    config.vector4_x_limited = False
                    x_limit_a = 0
                    if vector4[0] > x_limit:
                        x_limit_a = vector4[0] - x_limit
                        vector4[0] = x_limit
                        config.vector4_x_limited = True
                    vector60 = copy.deepcopy(twice_ident_point)
                    saved_ident_pose[carton_dir] = [vector4[0], vector4[1], euler1['w']]  # 保存本次二次识别的x/y与识别姿态角w(限位后,即实际执行值)
                    config.log.logger.info(f"保存二次识别定位: carton_dir={carton_dir}, x/y/w={saved_ident_pose[carton_dir]}, vector60={vector60}")
                    fanye_euler = copy.deepcopy(euler1)#0,90,90+angle
                    print(f"z:{config.box[0]['z']}")
                    # if  config.box[0]['z'] ==0 or config.box[0]['z'] < -886 or config.box[0]['z'] > -700:
                    # if  config.box[0]['z'] ==0 or config.box[0]['z'] < -900 or config.box[0]['z'] > -700:
                    if  config.box[0]['z'] ==0 or config.box[0]['z'] < -900 or config.box[0]['z'] > -450:
                        # 该位置判定为无纸箱: 由 action 21 累计, 连续6个位置无箱则判无拆垛托盘
                        no_carton_at_pos = True
                        config.action = 21
                    else:
                        _clear_alarm("1004")   # 识别到纸箱, 说明拆垛托盘在位, 清除历史"无可用拆垛托盘"报警
                        # 来源托盘纸箱堆叠推算(仅日志校验): 每层2箱; carton_dir=0→当前层还剩2箱, =1→当前层只剩1箱
                        if carton_height >= 0:
                            n_layers = carton_height + 1
                            n_cartons = 2*carton_height + (2 if carton_dir == 0 else 1)
                            n_spindles = n_cartons * real_spindle_count
                            # 续用同一托盘时, 上个任务可能因达到下发数量而在中途结束, 已开纸箱内留有余锭;
                            # 本任务开始会先把余锭取走(计入sdgs2), 这部分已取走的纱锭也要计入可用总数, 否则误报2048
                            n_spindles_total = n_spindles + sdgs2
                            # 异常报警2048: 当前托盘可用纱锭数少于RCS下发个数时报警(每托盘只判断一次)
                            if not pallet_stack_checked:
                                pallet_stack_checked = True
                                if n_spindles_total < sdgs1:
                                    _add_alarm("error", "2048", "拆垛物料不足",
                                               describe=f"拆垛物料不足: 当前托盘可用{n_spindles_total}锭(剩余{n_cartons}箱={n_spindles}锭+本任务已取{sdgs2}锭) < RCS下发{sdgs1}锭",
                                               method="检查来源托盘纸箱数量与码垛状态, 补齐物料后重新下发任务",
                                               reason=f"carton_height={carton_height}, carton_dir={carton_dir}, 层数={n_layers}, 每箱纱锭={real_spindle_count}, 本任务已取={sdgs2}")
                            config.log.logger.info(f"来源托盘剩余: 层数={n_layers}, 箱数={n_cartons}, 纱锭数={n_spindles}+本任务已取{sdgs2}={n_spindles_total} (carton_height={carton_height}, carton_dir={carton_dir}, 每箱纱锭={real_spindle_count})")                       
                        # 第一次看箱若已合格(倾斜/方正/深度均达标)则跳过第二次看箱, 直接用本次箱点(省一次typeID 9)
                        avgHight1 = (config.box[0]['z']+config.box[1]['z']+config.box[2]['z']+config.box[3]['z'])/4
                        tilt_bad = (abs(angle)>1.5 or abs(config.box[0]['y']+config.box[2]['y'])>30 + 2*x_limit_a or abs(config.box[1]['x']+config.box[3]['x'])>30)
                        skip_second_look = (not tilt_bad) and (-900 < avgHight1 < -600)
                        config.log.logger.info(f"看箱判定: angle={angle:.3f}, avgHight1={avgHight1:.1f}, 倾斜超差={tilt_bad}, 跳过第二次看箱={skip_second_look}")
                        if skip_second_look:
                            # 参考系统一到第一次看箱的(vector0,euler0), 使 action 3 的 GetRealPoint 口径一致
                            vector4 = copy.deepcopy(vector0)
                            euler1 = copy.deepcopy(euler0)
                            config.action = 3
                        else:
                            links = IdentificationAction1(vector4,euler1,vector4[2])
                            config.links = IdentificationCmd1(links,9)
                            config.action = 3
                            vector0 = copy.deepcopy(vector4)
                            euler0 = copy.deepcopy(euler1)
                    if not skip_second_look:
                        config.box = []
                    #config.box.append({'x': -200,'y':-300,'z':-750})
                    #config.box.append({'x': 200,'y':-300,'z':-750})
                    #config.box.append({'x': 200,'y':300,'z':-750})
                    #config.box.append({'x': -200,'y':300,'z':-750})                    
                else:
                    config.action = 1
                    
        if config.action == 3:#识别切缝方向 #
            if getStep() == False: 
                # CS1 测试: 中缝识别只在开始做1次; 若切缝高度异常等原因重进动作3(中缝点会重新识别生成),
                # 清空缓存, 让下一轮动作4以新中缝点为基准重算左右切缝识别点
                if getattr(config, 'cs1_mode', False):
                    config.cs1_seam_points = None
                if len(config.box) >0:
                    avgHight = (config.box[0]['z']+ config.box[1]['z'] + config.box[2]['z'] + config.box[3]['z'])/4
                    config.box0 = copy.deepcopy(config.box)
                    print(f"avgHight:{avgHight}")
                    angle = math.atan2((config.box[1]['x']-config.box[2]['x']),(config.box[2]['y']-config.box[1]['y']))/math.pi*180
                    # if abs(config.box[1]['x']+config.box[3]['x'])>15 or abs(angle)>1.5 or abs(config.box[0]['y']+config.box[2]['y'])>15:
                    if (abs(angle)>1.5 or abs(config.box[0]['y']+config.box[2]['y'])>30 + 2*x_limit_a or abs(config.box[1]['x']+config.box[3]['x'])>30) :#and not config.vector4_x_limited:
                        print(f"config:{abs(config.box[1]['x']+config.box[3]['x'])}")
                        print(f"angle:{angle}")
                        print(f"x_limit_a:{x_limit_a}")
                        print(f"box:{abs(config.box[0]['y']+config.box[2]['y'])}")
                        vector0 = copy.deepcopy(vector4) 
                        euler0 = copy.deepcopy(euler1)
                        config.log.logger.info("识别切缝方向失败,重新识别纸箱")
                        config.action = 2
                    # elif avgHight > -860 and avgHight < -760: 
                    # 
                    # elif avgHight > -900 and avgHight < -760:    
                    elif avgHight > -900 and avgHight < -600:                   
                        vector40 = GetRealPoint(vector4,np.array([config.box[0]['x'],config.box[0]['y'],config.box[0]['z']]),euler1,vector1)
                        vector41 = GetRealPoint(vector4,np.array([config.box[1]['x'],config.box[1]['y'],config.box[1]['z']]),euler1,vector1)
                        vector42 = GetRealPoint(vector4,np.array([config.box[2]['x'],config.box[2]['y'],config.box[2]['z']]),euler1,vector1)
                        vector43 = GetRealPoint(vector4,np.array([config.box[3]['x'],config.box[3]['y'],config.box[3]['z']]),euler1,vector1)
                        vectorqs = (vector40 + vector41 )/2    
                        vectorzz = (vector42 + vector43 )/2
                        config.log.logger.info(f"纸箱角点世界坐标: vector4={vector4}, vector1={vector1}, vector40={vector40}, vector41={vector41}, vector42={vector42}, vector43={vector43}, vectorqs={vectorqs}, vectorzz={vectorzz}")                
                        config.database.insert(str(current_time),config.action*1000+0,config.box0[0]['x'],config.box0[0]['y'],config.box0[0]['z'],vector40[0],vector40[1],vector40[2])
                        config.database.insert(str(current_time),config.action*1000+1,config.box0[1]['x'],config.box0[1]['y'],config.box0[1]['z'],vector41[0],vector41[1],vector41[2])
                        config.database.insert(str(current_time),config.action*1000+2,config.box0[2]['x'],config.box0[2]['y'],config.box0[2]['z'],vector43[0],vector42[1],vector42[2])
                        config.database.insert(str(current_time),config.action*1000+3,config.box0[3]['x'],config.box0[3]['y'],config.box0[3]['z'],vector43[0],vector43[1],vector43[2])

                        vectorLenth = (vector41 - vector42 +vector40 - vector43)/4
                        vectorWidth = (vector41 - vector40 +vector42 - vector43)/4

                        Lenth = (vectorLenth[0]**2+vectorLenth[1]**2+vectorLenth[2]**2)**0.5
                        Width = (vectorWidth[0]**2+vectorWidth[1]**2+vectorWidth[2]**2)**0.5#纸箱宽度
                        config.log.logger.info(f"角点计算 纸箱Lenth={Lenth:.2f}, Width={Width:.2f}, vectorLenth={vectorLenth}, vectorWidth={vectorWidth}")
                        # 纸箱尺寸校验(报警2049 物料不匹配): 实测 2*Lenth(长)/2*Width(宽) 与规格比对, 误差>50mm 判为装错纸箱
                        BOX_SIZE_TOL = 50
                        if box_len > 0 and box_wid > 0:
                            err_len = abs(2*Lenth - box_len)
                            err_wid = abs(2*Width - box_wid)
                            config.log.logger.info(f"纸箱尺寸校验: 实测长={2*Lenth:.1f} 宽={2*Width:.1f} | 规格长={box_len} 宽={box_wid} | 误差=({err_len:.1f},{err_wid:.1f}) 容差={BOX_SIZE_TOL}")
                            if err_len > BOX_SIZE_TOL or err_wid > BOX_SIZE_TOL:
                                _add_alarm("error", "2049", "物料不匹配",
                                           describe=f"物料不匹配: 实测纸箱{2*Lenth:.1f}x{2*Width:.1f}mm, 规格{box_len}x{box_wid}mm, 误差({err_len:.1f},{err_wid:.1f})mm 超过{BOX_SIZE_TOL}mm",
                                           method="检查来源托盘纸箱规格是否与下发物料一致, 更换正确纸箱后重新下发任务",
                                           reason=f"carton_numder={config.carton_numder} 物料与纸箱实物尺寸不符")
                                _set_task_error(2049, "Material mismatch")
                                config.action = 1001
                                continue
                        
                        euler1['w'] += angle #0,90,90+angle+angle
                        euler_vis = {'u':0, 'v':90, 'w':euler1['w']-euler0_0['w']}#0,90,angle+angle
                        point_left = 0.5*vector42+0.5*vector43
                        point_right = 0.5*vector40+0.5*vector41
                        point_vis = 0.5*point_left+0.5*point_right

                        twice_ident_point = GetTwiceIdentPoint(point_vis,vector1,euler_vis,450)
                        vector5 = copy.deepcopy(twice_ident_point)
                            
                        # input("请确认是否继续")
                        links = IdentificationAction1(vector5,euler_vis,vector5[2]) 
                        config.links = IdentificationCmd1(links,10) 

                        config.database.insert(str(current_time),100,vector5[0],vector5[1],vector5[2],euler_vis['u'],euler_vis['v'],euler_vis['w'])
                        
                        config.action = 4
                        config.line_box = []
                        #config.line_box.append({'x': 200,'y':0,'z':-400})
                        #config.line_box.append({'x': -200,'y':0,'z':-400})
                    else:
                        config.log.logger.info("识别纸箱层异常，任务失败")
                        config.action = 1001
                else:
                    config.log.logger.info("无纸箱信息,再次识别纸箱")
                    config.action = 2

        if config.action == 4:
            if getStep() == False: 
                # CS1 测试: 首轮保存中缝点与中缝识别点, 之后每轮还原, 保证左右切缝识别点基准一致(只有识别位置在扰动)
                # 注意: vector5 在动作4末尾会被覆盖成切缝识别点, 循环时需要还原成动作3的中缝识别点再算世界坐标
                if getattr(config, 'cs1_mode', False):
                    if config.cs1_seam_points is None:
                        config.cs1_seam_points = copy.deepcopy(config.line_box)
                        config.cs1_seam_ident_point = copy.deepcopy(vector5)
                        config.log.logger.info(f"CS1 中缝点已保存(共{len(config.cs1_seam_points)}点): {config.cs1_seam_points}, "
                                               f"中缝识别点={config.cs1_seam_ident_point}")
                    else:
                        config.line_box = copy.deepcopy(config.cs1_seam_points)
                        vector5 = copy.deepcopy(config.cs1_seam_ident_point)
                        config.log.logger.info(f"CS1 还原中缝点与中缝识别点: 中缝点={config.cs1_seam_points}, 中缝识别点={vector5}")
                vector_line_centre = []
                xuhao = 0
                angle = math.atan2((config.line_box[0]['y']-config.line_box[1]['y']),(config.line_box[0]['x']-config.line_box[1]['x']))/math.pi*180
                config.log.logger.info(f"中缝angle:{angle}")
                # angle = 0
                for i in config.line_box:
                    current_time = datetime.now()
                    xuhao += 1
                    # vector_vis0 = np.array([i['x'],i['y'],i['z']])
                    vector_vis0 = np.array([i['x'],0,i['z']])  # 不使用视觉y(置0)
                    real_point = GetRealPoint(vector5,vector_vis0,euler_vis,vector1)#0,90,angle+angle
                    vector_line_centre.append(real_point)
                    #config.database.insert(str(current_time),700+ xuhao,vector_vis0[0],vector_vis0[1],vector_vis0[2],vector_pos[0],vector_pos[1],vector_pos[2])
                    config.database.insert(str(current_time),config.action*1000+0,vector_vis0[0],vector_vis0[1],vector_vis0[2],real_point[0],real_point[1],real_point[2])

                if carton_dir == 0:
                    point_left =  vector_line_centre[1]
                    point_right = vector_line_centre[0]
                    # duodupy = 0
                else:
                    point_left =  vector_line_centre[0]
                    point_right = vector_line_centre[1]
                    # duodupy = 0

                point_vis = 1*point_left+0*point_right
                point_vis[2] = (1*point_left[2]+1*point_right[2])/2 #均值point_left
                euler1 = copy.deepcopy(euler_vis)#0,90,angle+angle
                euler1['w'] = (angle+euler0_0['w']+euler_vis['w'])#0,90,90+angle+angle+angle 
                twice_ident_point = GetTwiceIdentPoint(point_vis,vector1,euler1,450)
                vector5 = copy.deepcopy(twice_ident_point)
                # vector5[1] += duodupy
                # CS1 测试: 基准采集轮(还没拿到基准)不扰动; 之后每轮右切缝识别点 x/y/z 各随机波动 ±cs1_perturb_mm(独立随机)
                if getattr(config, 'cs1_mode', False):
                    if config.cs1_baseline is None:
                        config.log.logger.info(f"CS1 基准采集 右切缝识别点不扰动: 识别点={vector5}")
                    else:
                        vector5_before = copy.deepcopy(vector5)
                        dpx = random.uniform(-config.cs1_perturb_mm, config.cs1_perturb_mm)
                        dpy = random.uniform(-config.cs1_perturb_mm, config.cs1_perturb_mm)
                        dpz = random.uniform(-config.cs1_perturb_mm, config.cs1_perturb_mm)
                        vector5[0] += dpx; vector5[1] += dpy; vector5[2] += dpz
                        config.log.logger.info(f"CS1 第{config.cs1_round+1}次 右切缝识别点扰动(±{config.cs1_perturb_mm}mm): "
                                               f"原识别点={vector5_before}, Δx={dpx:.2f} Δy={dpy:.2f} Δz={dpz:.2f}, 扰动后={vector5}")
                test_pos = {'x': int(vector5[0]*1000), 'y': int(vector5[1]*1000), 'z': int(vector5[2]*1000),
                            'u': int(euler1['u']*1000), 'v': int(euler1['v']*1000), 'w': int(euler1['w']*1000)}
                ok, adj_pos = AdjustPosByLimit(test_pos, "IdentAction_right", adjust_axis='x')
                if ok and adj_pos != test_pos:
                    vector5[0] = adj_pos['x'] / 1000.0
                    config.log.logger.info("超限矫正")

                links = IdentificationAction1(vector5,euler1,vector5[2]) 
                if links is False and getattr(config, 'cs1_mode', False):
                    # CS1 测试: 扰动后轨迹超限, 本轮记为无效/错误并重试(不中断测试)
                    config.cs1_round += 1
                    config.cs1_invalid_rounds += 1
                    config.cs1_error_rounds += 1
                    config.log.logger.warning(f"CS1 右切缝识别点轨迹超限, 本轮记为错误(第{config.cs1_round}/{config.cs1_total_rounds}次)")
                    config.action = 1000 if config.cs1_round >= config.cs1_total_rounds else 4
                    continue
                config.links = IdentificationCmd2(links,11,0) #识别长切缝右侧

                config.database.insert(str(current_time),100,vector5[0],vector5[1],vector5[2],euler1['u'],euler1['v'],euler1['w'])
                config.action = 5
                config.line_box = []
                #for i in range(0,20):
                #    config.line_box.append({'x': 0,'y':175-25*i,'z':-400,'angle':0,'code':0})

        if config.action == 5:
            if getStep() == False:
                flag = 0
                for i in config.line_box:
                    if i['z'] <-500 or i['z'] >-400:
                        flag = 1
                if len(config.line_box) >0  and flag == 0:
                    config.database.insert(str(current_time),101,config.currentPos['x'],config.currentPos['y'],config.currentPos['z'],config.currentPos['u'],config.currentPos['v'],config.currentPos['w'])
                    point_vis = 0*point_left+1*point_right
                    point_vis[2] = (1*point_left[2]+1*point_right[2])/2 #均值point_right
                    twice_ident_point = GetTwiceIdentPoint(point_vis,vector1,euler1,450)#0,90,90+angle+angle+angle 
                    vector5_2 = copy.deepcopy(twice_ident_point)
                    # vector5_2[1] += duodupy
                    # CS1 测试: 基准采集轮(还没拿到基准)不扰动; 之后每轮左切缝识别点 x/y/z 各随机波动 ±cs1_perturb_mm(独立随机)
                    if getattr(config, 'cs1_mode', False):
                        if config.cs1_baseline is None:
                            config.log.logger.info(f"CS1 基准采集 左切缝识别点不扰动: 识别点={vector5_2}")
                        else:
                            vector5_2_before = copy.deepcopy(vector5_2)
                            dpx = random.uniform(-config.cs1_perturb_mm, config.cs1_perturb_mm)
                            dpy = random.uniform(-config.cs1_perturb_mm, config.cs1_perturb_mm)
                            dpz = random.uniform(-config.cs1_perturb_mm, config.cs1_perturb_mm)
                            vector5_2[0] += dpx; vector5_2[1] += dpy; vector5_2[2] += dpz
                            config.log.logger.info(f"CS1 第{config.cs1_round+1}次 左切缝识别点扰动(±{config.cs1_perturb_mm}mm): "
                                                   f"原识别点={vector5_2_before}, Δx={dpx:.2f} Δy={dpy:.2f} Δz={dpz:.2f}, 扰动后={vector5_2}")
                    test_pos = {'x': int(vector5_2[0]*1000), 'y': int(vector5_2[1]*1000), 'z': int(vector5_2[2]*1000),
                                'u': int(euler1['u']*1000), 'v': int(euler1['v']*1000), 'w': int(euler1['w']*1000)}
                    ok, adj_pos = AdjustPosByLimit(test_pos, "IdentAction_left", adjust_axis='x')
                    if ok and adj_pos != test_pos:
                        vector5_2[0] = adj_pos['x'] / 1000.0
                        config.log.logger.info("超限矫正")
                    line_left = copy.deepcopy(config.line_box)

                    links = IdentificationAction1(vector5_2,euler1,vector5_2[2]) 
                    if links is False and getattr(config, 'cs1_mode', False):
                        # CS1 测试: 扰动后轨迹超限, 本轮记为无效/错误并重试(不中断测试)
                        config.cs1_round += 1
                        config.cs1_invalid_rounds += 1
                        config.cs1_error_rounds += 1
                        config.log.logger.warning(f"CS1 左切缝识别点轨迹超限, 本轮记为错误(第{config.cs1_round}/{config.cs1_total_rounds}次)")
                        config.action = 1000 if config.cs1_round >= config.cs1_total_rounds else 4
                        continue
                    config.links = IdentificationCmd2(links,11,1) 

                    config.database.insert(str(current_time),102,vector5_2[0],vector5_2[1],vector5_2[2],euler1['u'],euler1['v'],euler1['w'])
                    config.action = 6  
                    config.line_box = []
                    #for i in range(0,20):
                    #    config.line_box.append({'x': 0,'y':287-25*i,'z':-400,'angle':0,'code':1})
                else:
                    if getattr(config, 'cs1_mode', False):
                        # CS1 测试: 识别结果高度异常时重试左右切缝识别(保持中缝点不变, 避免比较基准漂移)
                        config.action = 4
                    else:
                        config.action = 3

        if config.action == 6:#计算缝隙坐标  需要改
            if getStep() == False: 
                flag = 0
                for i in config.line_box:
                    if i['z'] <-500 or i['z'] >-400:
                        flag = 1
                config.database.insert(str(current_time),103,config.currentPos['x'],config.currentPos['y'],config.currentPos['z'],config.currentPos['u'],config.currentPos['v'],config.currentPos['w'])
                if len(config.line_box) >0 and flag == 0:
                    euler10 = { 'u':euler1['u'], 'v':euler1['v'], 'w':euler1['w'] }#切割长缝时刀片的姿态#0,90,90+angle+angle+angle 
                    euler10_2 = { 'u':euler10['u'], 'v':euler10['v'], 'w':euler10['w']-euler0_0['w'] }#切割短缝时刀片的姿态#0,90,angle+angle+angle
                    if carton_dir == 0:
                        euler10_11 = { 'u':euler1['u'], 'v':euler1['v'], 'w':euler1['w']-45 }#切割长缝时刀片的姿态#0,90,90+angle+angle+angle -45
                        euler10_211 = { 'u':euler10['u'], 'v':euler10['v'], 'w':euler10['w']-euler0_0['w'] -45 }#切割短缝时刀片的姿态#0,90,angle+angle+angle-45
                    if carton_dir == 1:
                        euler10_11 = { 'u':euler1['u'], 'v':euler1['v'], 'w':euler1['w']+135 }#切割长缝时刀片的姿态#0,90,90+angle+angle+angle -45
                        euler10_211 = { 'u':euler10['u'], 'v':euler10['v'], 'w':euler10['w']-euler0_0['w'] -45 }#切割短缝时刀片的姿态#0,90,angle+angle+angle-45
                    if carton_dir == 0:
                        # vector10 = np.array([267.72372349 ,   11.5, 318.87578845])
                        # 2026-09-24: 切割点世界X整体+40(Y/Z不变), dy=-28.7687, dz=+27.7914 (w=45.99-180镜像)
                        # vector10 = np.array([267.72372349 ,   -17.2687, 346.6672])
                        # 2026-09-27 重新标定: 左右为同一物理刀尖,统一单值
                        # 2026-10-07: 改用"针尖定点旋转"反解的统一值(左右为同一物理刀尖); 旧值: [314.29237485, 16.19118739, 301.24587833]
                        vector10 = np.array([314.206, 13.578, 304.247])
                        # 旧值: np.array([262.96201915 ,   21.06004463, 320.83423741])
                    if carton_dir == 1:
                        # vector10 = np.array([262.72372349 ,   1.14363711, 307.65578845])
                        # vector10 = np.array([262.72372349,   8.05363711, 314.87578845]) #原来
                        # 2026-09-24: 切割点世界X整体+40(Y/Z不变), dy=+28.7687, dz=-27.7914 (按日志w=45.99标定)
                        # vector10 = np.array([262.72372349 ,   29.9124, 279.8644])
                        # 2026-09-27 重新标定: 左右为同一物理刀尖,统一单值
                        # 2026-09-28: 右侧切缝点世界Y-6mm(X/Z不变), 按w=45.32°算 Δv10=(0, 6cos w, 6sin w)=(0,+4.220,+4.266)
                        # 2026-10-05: 右侧切缝点世界Y-4mm(X/Z原理同下), 按w=45.316°算 Δv10=(0, -2cos w, -2sin w)=(0,-1.40639,-1.42199)
                        # 2026-10-07: 统一为"针尖定点旋转"反解值, 与左侧同值; 旧值(10-05): [309.29237485, 19.0048, 304.0899]
                        vector10 = np.array([314.206, 13.578, 304.247])
                        # 旧值(09-28 世界Y-6mm): np.array([309.29237485 ,   20.4112, 305.5119])
                        # 旧值(9-28 -3mm): np.array([314.29237485 ,   18.3008, 303.3789])
                        # 旧值(9-27统一单值): np.array([314.29237485 ,   16.19118739, 301.24587833])
                        # 旧值: np.array([262.96201915 ,   21.06004463, 320.83423741])
                    vector10_2 = revolve(euler10_11,vector10)#刀片偏移坐标 需要改

                    # 斜45°验证: 刀片姿态在直切基础上旋转±45°, 用于核对斜切位置是否正确
                    # 切割点(real_point)与刀片姿态无关, 转45°只改变刀尖相对法兰的偏移向量; 保持切割点不动时法兰需移动 -delta_45
                    vector10_45_list = []
                    for dw45 in (-45, 45):
                        euler10_45 = { 'u':euler10_11['u'], 'v':euler10_11['v'], 'w':euler10_11['w'] + dw45 }
                        vector10_2_45 = revolve(euler10_45,vector10)
                        delta_45 = vector10_2_45 - vector10_2
                        vector10_45_list.append((dw45, vector10_2_45, delta_45))
                        config.log.logger.info(f"斜{dw45:+d}°验证: 直切偏移={vector10_2}, 斜{dw45:+d}°偏移={vector10_2_45}, 偏移差={delta_45}")

                    line_right = copy.deepcopy(config.line_box)
                    vector_line_left = []
                    vector_line_right = []
                    xuhao = 0

                    config.log.logger.info(f"左侧切缝识别点vector5={vector5}, 识别高度z={vector5[2]:.3f}")
                    for i in line_left:
                        current_time = datetime.now()
                        xuhao += 1
                        vector_vis0 = np.array([i['x'],i['y'],i['z']])
                        real_point = GetRealPoint(vector5,vector_vis0,euler1,vector1)
                        clamp_point = GetThePinchPoint(real_point,euler10_11,vector10)
                        vector_line_left.append(clamp_point)
                        config.log.logger.info(f"左侧切缝第{xuhao}点: vector_vis0={vector_vis0}, clamp_point={clamp_point}")
                        config.database.insert(str(current_time),config.action*1000+200+ xuhao,vector_vis0[0],vector_vis0[1],vector_vis0[2],clamp_point[0],clamp_point[1],clamp_point[2])

                    xuhao = 0
                    config.log.logger.info(f"右侧切缝识别点vector5_2={vector5_2}, 识别高度z={vector5_2[2]:.3f}")
                    for i in line_right:
                        current_time = datetime.now()
                        xuhao += 1
                        vector_vis0 = np.array([i['x'],i['y'],i['z']])
                        real_point = GetRealPoint(vector5_2,vector_vis0,euler1,vector1)
                        clamp_point = GetThePinchPoint(real_point,euler10_11,vector10)
                        vector_line_right.append(clamp_point)
                        config.log.logger.info(f"右侧切缝第{xuhao}点: vector_vis0={vector_vis0}, clamp_point={clamp_point}")
                        config.database.insert(str(current_time),config.action*1000+300+ xuhao,vector_vis0[0],vector_vis0[1],vector_vis0[2],clamp_point[0],clamp_point[1],clamp_point[2])

                    sorted_data = SlitCoordinate(vector_line_left,vector_line_right)

                    # ===== CS1 测试: 由左右两缝计算切中缝轨迹(SlittingAction轨迹口径), 与组内第1次逐点比较, 不执行切中缝 =====
                    if getattr(config, 'cs1_mode', False):
                        try:
                            traj_cs1 = BuildSlittingTrajectory(sorted_data,carton_dir,carton_height)
                            cs1_done = CS1RecordTrajectory(traj_cs1,carton_dir,carton_height)
                        except Exception as cs1_err:
                            config.log.logger.error(f"CS1 本轮计算/比较异常: {cs1_err}")
                            config.cs1_round += 1
                            config.cs1_invalid_rounds += 1
                            config.cs1_error_rounds += 1
                            cs1_done = config.cs1_round >= config.cs1_total_rounds
                            if cs1_done:
                                config.log.logger.info(f"===== CS1 切缝重复性测试结束(末次异常): 共测试{config.cs1_round}次, "
                                                       f"中缝错误{config.cs1_error_rounds}次, 无效{config.cs1_invalid_rounds}次 =====")
                        if cs1_done:
                            config.cs1_mode = False
                            rcs.act_status = 4
                            rcs2.act_status = 4
                            rcs.arm_status = 0
                            rcs2.arm_status = 0
                            config.action = 1000
                        else:
                            config.action = 4   # 不切中缝, 直接下一轮扰动识别左右切缝
                        continue

                    vector14 = sorted_data[0]#刀片切割缝隙时左侧端点坐标
                    vector15 = sorted_data[len(sorted_data)-1]#刀片切割缝隙时右侧端点坐标    
                    vectorqs_1 = GetThePinchPoint(vectorqs,euler10_11,vector10)
                    vectorzz_1 = GetThePinchPoint(vectorzz,euler10_11,vector10)
                    # vector14 = vectorzz_1
                    # vector15 = vectorqs_1 
                    config.log.logger.info(f"切缝端点与中点夹取点: vector14={vector14}, vector15={vector15}, vectorqs={vectorqs}, vectorzz={vectorzz}, vectorqs_1={vectorqs_1}, vectorzz_1={vectorzz_1}")
                    # input(f"请确认是否正确")
                    vector10_3 = revolve(euler10_211,vector10)#切割左侧胶带的刀片偏移 需要改
                    vector10_4 = revolve(euler10_211,vector10)#切割右侧胶带的刀片偏移 需要改
                    config.log.logger.info(f"胶带刀片偏移: euler10_211={euler10_211}, vector10_3={vector10_3}, vector10_4={vector10_4}")

                    vector31 =revolve(euler10_2,np.array([0,40,0]))#胶带宽度设置为40
                    vector32 =revolve(euler10_2,np.array([0,-40,0]))#胶带宽度设置为40
                    
                    vector133 = vector15 + vector10_2 + vector32 - vector10_4#右侧胶带切割终点
                    vector134 = vector15 + vector10_2 + vector31 - vector10_4#右侧胶带切割起点
                    vector135 = vector14 + vector10_2 + vector32 - vector10_3#左侧胶带切割终点
                    vector136 = vector14 + vector10_2 + vector31 - vector10_3#左侧胶带切割起点

                    fanxianghight = (sorted_data[19][2]+sorted_data[20][2]+sorted_data[21][2])/3+vector10_2[2]
                   
                    vector16 = np.array([vector14[0],vector14[1],vector14[2]])
                    derstarthig = sorted_data[1][2] - sorted_data[0][2]
                    derendhig = sorted_data[len(sorted_data)-2][2] - sorted_data[len(sorted_data)-1][2]

                    starhig = vector14[2]
                    starVector = vector14+vector10_2                  
                    endhig = vector15[2]
                    endVector = vector15+vector10_2                    
                    starVector[2] =  fanxianghight
                    endVector[2] =  fanxianghight
                    vectorLenth = (starVector - endVector)/2
                    Lenth = (vectorLenth[0]**2+vectorLenth[1]**2+vectorLenth[2]**2)**0.5
                    config.log.logger.info(f"切缝计算 Lenth(半缝长)={Lenth:.2f}, starVector={starVector}, endVector={endVector}")
                    for dw45, vector10_2_45, delta_45 in vector10_45_list:
                        # 保持切割点不动、刀片转45°时: 法兰需从直切位置移动 -delta_45, 即走到 clamp_point - delta_45
                        config.log.logger.info(f"斜{dw45:+d}°验证: 切割点不动时法兰应走到 起点={vector14}{vector14-delta_45}, 终点={vector15}{vector15-delta_45}, "
                                               f"相对直切法兰平移={np.round(-delta_45,2)}")
                    config.action = 7
                    #config.action = 10
                else:
                    if getattr(config, 'cs1_mode', False):
                        # CS1 测试: 识别结果高度异常时重试左右切缝识别(保持中缝点不变, 避免比较基准漂移)
                        config.action = 4
                    else:
                        config.action = 3
                    
        if config.action == 7:#长缝切缝动作
            if getStep() == False:  
                if vector14[2]>125 and vector15[2]>125:#识别高度符合要求执行动作，否则重新识别
                    config.log.logger.info(f"sorted_data: {sorted_data}")
                    # input("请确认是否继续")
                    config.links = SlittingAction(sorted_data,euler10_11,carton_dir,carton_height) #需要改
                    if len(sorted_data) == 0:
                        config.action = 8
                        qiecount = 2

                
        if config.CUT_ORDER == "left_first":
            # 先左后右: action 8 = 左侧切缝, action 9 = 右侧切缝
            if config.action == 8:#将左侧切缝分6刀切完
                if getStep() == False:
                    qiecount -= 1
                    if(qiecount == 1):
                        # vector_qie = np.array([20,0,-3+derstarthig])
                        vector_qie = np.array([10,0,-3+derstarthig])
                    else:
                        # vector_qie = np.array([10,0,-3])  
                        vector_qie = np.array([5,0,-3])               
                    config.links = SlittingAction2(vector135,vector136,vector_qie,euler10_211)
                    if config.links == False:
                        config.action = 1001
                        continue
                    if(qiecount == 0):
                        qiecount = 2
                        config.action = 9

            if config.action == 9:#将右侧切缝分6刀切完
                if getStep() == False:  
                    qiecount -= 1
                    if(qiecount == 1):
                        # vector_qie = np.array([-20,0,-3+derendhig])
                        vector_qie = np.array([-10,0,-3+derendhig])
                    else:
                        # vector_qie = np.array([-10,0,-3])  
                        vector_qie = np.array([-5,0,-3])     
                    config.links = SlittingAction2(vector133,vector134,vector_qie,euler10_211) #需要改
                    if config.links == False:
                        config.action = 1001
                        continue
                    if(qiecount == 0):
                        config.action = 10
        else:
            # 先右后左 (默认): action 8 = 右侧切缝, action 9 = 左侧切缝
            if config.action == 8:#将右侧切缝分6刀切完
                if getStep() == False:  
                    qiecount -= 1
                    # if(qiecount == 1):
                    #     vector_qie = np.array([-40,0,0+derendhig])
                    # else:
                    #     vector_qie = np.array([-25,0,0])      
                    if(qiecount == 1):
                        # vector_qie = np.array([-20,0,-3+derendhig])
                        vector_qie = np.array([-7,0,-3+derendhig])
                    else:
                        # vector_qie = np.array([-10,0,-3])  
                        vector_qie = np.array([-3,0,-3])     
                    config.links = SlittingAction2(vector133,vector134,vector_qie,euler10_211) #需要改
                    if config.links == False:
                        config.action = 1001
                        continue
                    if(qiecount == 0):
                        qiecount = 2
                        config.action = 9

            if config.action == 9:#将左侧切缝分6刀切完
                if getStep() == False:
                    qiecount -= 1
                    if(qiecount == 1):
                        # vector_qie = np.array([20,0,-3+derstarthig])
                        vector_qie = np.array([7,0,-3+derstarthig])
                    else:
                        # vector_qie = np.array([10,0,-3])  
                        vector_qie = np.array([3,0,-3])               
                    config.links = SlittingAction2(vector135,vector136,vector_qie,euler10_211)
                    if config.links == False:
                        config.action = 1001
                        continue
                    if(qiecount == 0):
                        config.action = 10

        if config.action == 10:#刀片围绕右边缘做翻箱动作
            if getStep() == False: 
                # vector_xipan = np.array([3.82524579, 185.32992087, 310.38751022])#翻箱片偏移
                #gui6.2
                vector_xipan = np.array([ -10.70160645  , 165.62001267 +10 , 300.4370298  ])#翻箱片偏移
                
                #vector_xipan = np.array([6.41459874,183.64143843,308.92476951])
                vector50 = 0.5*starVector+0.5*endVector#中心点
                config.log.logger.info(f"翻页10 缝中心点vector50={vector50}, fanxianghight={fanxianghight}")
                #vector50[1] = vector50[1] - frequency*7
                #
                vector53 = np.array([0,Width + 15,0])#旋转偏移
                vector51 = vector50 - revolve({ 'u':0, 'v':0, 'w':euler1['w']-euler0_0['w'] },vector53)
                vector56 = vector51 + 0.7*revolve({ 'u':0, 'v':0, 'w':euler1['w']-euler0_0['w'] },np.array([Lenth,0,0]))
                #9.24
                vector53_2 = vector53-np.array([0,20,0])
                #if carton_dir == 0:
                #    vector80 = 0.5*starVector+0.5*endVector + revolve({ 'u':0, 'v':0, 'w':euler1['w']-euler0_0['w'] },vector53)
                #else:
                vector80 = 0.5*starVector+0.5*endVector - revolve({ 'u':0, 'v':0, 'w':euler1['w']-euler0_0['w'] },vector53)
                
                derW = euler1['w']-euler0_0['w']
                firstEuler = { 'u':-90, 'v':15, 'w':-90+derW}
                twiceEuler = { 'u':-90, 'v':0, 'w':-90+derW}
                kaixiangangle = 22.5
                mouldEuler = {  'u':0+kaixiangangle, 'v':0, 'w':derW }

                #按照长边偏移来设定旋转点
                vector51 = vector51 + revolve({ 'u':0, 'v':0, 'w':euler1['w']-euler0_0['w'] },np.array([(Lenth-Width)*0.5,0,0]))#旋转点(长边偏移)

                if rule == 1:
                    config.action = 200
                else:
                    config.action = 11
                derVector1 = np.array([0,20,-15])  # 增加插入深度从-15到-25
                derVector2 = np.array([0,-25,-20])  # 增加插入深度从-20到-30
                config.links = MouldTurnoverAction(mouldEuler,vector_xipan,vector51,vector53,vector53_2,vector56,firstEuler,twiceEuler,derW,carton_height,derVector1,derVector2)
                if config.links == False:
                    config.action = 1001
                    continue
        if config.action == 200:#前往中心点识别是否翻起，并确认下一片的翻箱点
            if getStep() == False: 
                
                center = copy.deepcopy(0.5*starVector+0.5*endVector)
                vector61 = GetTwiceIdentPoint(center,vector1,euler1,800)
                poss = []
                if carton_height == 2:
                    default_poss0 = {'x':int(-0.038*1000),'y':int(18.407*1000),'z':int(-41.890*1000),'u':int(-0.098*1000),'v':int(23.482*1000),'w':int(0.087*1000)}
                   
                else:
                    default_poss0 = {'x':int(0*1000),'y':int(-1.408*1000),'z':int(-41.890*1000),'u':int(-0.082*1000),'v':int(55.569*1000),'w':int(0.046*1000)}
                # 动态生成过渡关节位置，限制x轴移动距离
                # poss.append(get_dynamic_transition_poss0(default_poss0))
                poss.append(default_poss0)
                poss.append({'x':int(vector61[0]*1000),'y':int(vector61[1]*1000),'z':int(vector61[2]*1000),'u':int(euler1['u']*1000),'v':int(euler1['v']*1000),'w':int(euler1['w']*1000)})
                ok, adj_pos = AdjustPosByLimit(poss[-1], "links_action16_0", adjust_axis='x')
                if ok:
                    poss[-1] = adj_pos
                config.setLinks.links_action16(poss,Lenth*2,Width*2,0)
                config.action = 201
            
        if config.action == 201:#确认是否翻起
            if getStep() == False: 

                vector_fanye1 = GetRealPoint(vector61,config.point[0][2],euler1,vector1)
                vector_fanye2 = GetRealPoint(vector61,config.point[1][2],euler1,vector1)
                vector_fanye3 = GetRealPoint(vector61,config.point[2][2],euler1,vector1)
                vector_fanye4 = GetRealPoint(vector61,config.point[3][2],euler1,vector1)
                vector_fanye10 = GetRealPoint(vector61,config.point[0][0],euler1,vector1)
                vector_fanye20 = GetRealPoint(vector61,config.point[1][0],euler1,vector1)
                vector_fanye30 = GetRealPoint(vector61,config.point[2][0],euler1,vector1)
                vector_fanye40 = GetRealPoint(vector61,config.point[3][0],euler1,vector1)
                vector_fanye12 = GetRealPoint(vector61,config.point[0][1],euler1,vector1)
                vector_fanye22 = GetRealPoint(vector61,config.point[1][1],euler1,vector1)
                vector_fanye32 = GetRealPoint(vector61,config.point[2][1],euler1,vector1)
                vector_fanye42 = GetRealPoint(vector61,config.point[3][1],euler1,vector1)
                if config.notice1 == 0 and config.notice2 == 0:
                    config.action = 1
                elif carton_dir == 0 and config.notice1 == 0 and config.notice2 == 1:                    
                    if abs(vector_fanye1[2]-fanxianghight)<60:
                        config.action = 11
                elif carton_dir == 1 and config.notice1 == 1 and config.notice2 == 0:
                    if abs(vector_fanye2[2]-fanxianghight)<60:
                        config.action = 11

                if config.action == 201:
                    config.log.logger.info("config.notice1 = %d, config.notice2 = %d, carton_dir = %d" % (config.notice1,config.notice2,carton_dir))
                    config.log.logger.info("vector_fanye1[2]-fanxianghight = %f, vector_fanye2[2]-fanxianghight = %f" % (abs(vector_fanye1[2]-fanxianghight),abs(vector_fanye2[2]-fanxianghight)))
                    frequency += 1
                    if frequency == 3:
                        config.log.logger.info("201次判断叶片是否翻起")
                        config.action = 1001
                    else :
                        config.action = 200

        if config.action == 11:#刀片围绕左边缘做翻箱动作
            if getStep() == False: 

                # vector_xipan = np.array([-46.70158978, 183.63014186, 310.40850719])
                #gui6.2
                # [ -0.70160645, 180.62001267, 320.4370298 ]
                vector_xipan = np.array([-56.70158978  , 175.63014186 , 300.40850719  ])
                vector50 = 0.5*starVector+0.5*endVector

                vector53 = np.array([0,-Width - 15,0])#旋转偏移
                vector51 = vector50 - revolve({ 'u':0, 'v':0, 'w':euler1['w']-euler0_0['w'] },vector53)#旋转点
                vector56 = vector51 + 0.7*revolve({ 'u':0, 'v':0, 'w':euler1['w']-euler0_0['w'] },np.array([Lenth,0,0]))

                if rule == 1:#规则的直接使用数据
                    if carton_dir == 0:
                        vector53 = revolve({ 'u':0, 'v':0, 'w':-euler1['w']+euler0_0['w'] }, vector_fanye1-vector51)
                    else:
                        vector53 = revolve({ 'u':0, 'v':0, 'w':-euler1['w']+euler0_0['w'] }, vector_fanye2-vector51)
                    vector51 = vector51 + revolve({ 'u':0, 'v':0, 'w':euler1['w']-euler0_0['w'] },np.array([vector53[0],0,0]))#旋转点
                    vector53[0] = 0
                else:
                    # vector51 = vector51 + revolve({ 'u':0, 'v':0, 'w':euler1['w']-euler0_0['w'] },np.array([Longsidecoe*Lenth,0,0]))#旋转点
                    # vector51 = vector51 + revolve({ 'u':0, 'v':0, 'w':euler1['w']-euler0_0['w'] },np.array([ 0,0,0]))
                    vector51 = vector51 + revolve({ 'u':0, 'v':0, 'w':euler1['w']-euler0_0['w'] },np.array([(Lenth-Width)*0.7,0,0]))#旋转点(长边偏移)
                    # vector53[0] = 0

                config.action = 202
                #9.24
                vector53_2 = vector53-np.array([0,-20,0])

                derW = euler1['w']-euler0_0['w']
                # v 起始-15°楔入插入，结束回正0°，与 action 12（下翻页）模式相同
                firstEuler = { 'u':-90, 'v':-15, 'w':-90+derW}
                twiceEuler = { 'u':-90, 'v':0, 'w':-90+derW}
                kaixiangangle = 22.5
                mouldEuler = { 'u':0-kaixiangangle, 'v':0, 'w':derW }

                derVector1 = np.array([0,-25,-15])  # 增加插入深度从-15到-25
                derVector2 = np.array([0,30,-20])  # 增加插入深度从-20到-30
                config.links =  MouldTurnoverAction(mouldEuler,vector_xipan,vector51,vector53,vector53_2,vector56,firstEuler,twiceEuler,derW,carton_height,derVector1,derVector2) 
                if config.links == False:
                    config.action = 1001
                    continue
        if config.action == 202:#识别2，3页翻箱
            if getStep() == False:
                poss = []
                center = copy.deepcopy(0.5*starVector+0.5*endVector)
                vector61 = GetTwiceIdentPoint(center,vector1,euler1,800)
                # CS2 测试: 除第1次(不扰动)外, 2、3页翻箱识别位 x/y/z 各随机 ±CS23_PERTURB_MM
                if getattr(config, 'cs23_mode', '') == 'CS2':
                    if config.cs23_round > 0:
                        cs2_ident_before = copy.deepcopy(vector61)
                        dpx = random.uniform(-config.cs23_perturb_mm, config.cs23_perturb_mm)
                        dpy = random.uniform(-config.cs23_perturb_mm, config.cs23_perturb_mm)
                        dpz = random.uniform(-config.cs23_perturb_mm, config.cs23_perturb_mm)
                        vector61[0] += dpx; vector61[1] += dpy; vector61[2] += dpz
                        config.log.logger.info(f"CS2 第{config.cs23_round+1}次 2、3页翻箱识别位扰动(±{config.cs23_perturb_mm}mm): "
                                               f"原识别位={cs2_ident_before}, Δx={dpx:.2f} Δy={dpy:.2f} Δz={dpz:.2f}, 扰动后={vector61}")
                    else:
                        config.log.logger.info(f"CS2 第1次 2、3页翻箱识别位不扰动: 识别位={vector61}")
                # if carton_height == 2:
                #     default_poss0 = {'x':int(-0.038*1000),'y':int(18.407*1000),'z':int(-25*1000),'u':int(-0.098*1000),'v':int(23.482*1000),'w':int(0.087*1000)}
                # else:
                #     default_poss0 = {'x':int(0*1000),'y':int(-1.408*1000),'z':int(-25*1000),'u':int(-0.082*1000),'v':int(55.569*1000),'w':int(0.046*1000)}
                if carton_height == 2:
                    default_poss0 = {'x':int(-0.038*1000),'y':int(17.407*1000),'z':int(-35.890*1000),'u':int(-0.078*1000),'v':int(34.234*1000),'w':int(0.052*1000)}
                else:
                    default_poss0 = {'x':int(-0.038*1000),'y':int(17.407*1000),'z':int(-35.890*1000),'u':int(-0.078*1000),'v':int(34.234*1000),'w':int(0.052*1000)}
                # 动态生成过渡关节位置，限制x轴移动距离
                poss.append(get_dynamic_transition_poss0(default_poss0))
                # poss.append(default_poss0)
                poss.append({'x':int(vector61[0]*1000),'y':int(vector61[1]*1000),'z':int(vector61[2]*1000),'u':int(euler1['u']*1000),'v':int(euler1['v']*1000),'w':int(euler1['w']*1000)})
                ok, adj_pos = AdjustPosByLimit(poss[-1], "links_action16_1", adjust_axis='x')
                if ok:
                    poss[-1] = adj_pos
                config.setLinks.links_action16(poss,Lenth*2,Width*2,1,rule)

                config.action = 203
                
        #if config.action == 203:#识别2，3页翻箱
        #    if getStep() == False:
        #        if config.notice1 == 1 and config.notice2 == 1  and config.notice3 == 0  and config.notice4 == 0:                    
        #            if config.point[2][2] > -850 and config.point[2][2]<-750 and config.point[3][2] > -850 and config.point[3][2]<-750:
        #                config.action = 12
        #            else:
        #                config.action = 200
        #        else:
        #            frequency += 1
        #            if frequency == 3:
        #                config.action = 9999999999
        #            else :
        #                config.action = 202
        if config.action == 203:#识别2，3页翻箱
            if getStep() == False:
                # CS2 测试: 只统计识别结果是否与期望一致, 循环识别, 不执行后续翻页
                if getattr(config, 'cs23_mode', '') == 'CS2':
                    cs2_done = CS23RecordNotice('CS2')
                    config.action = 1000 if cs2_done else 202
                    continue
                vector_fanye1 = GetRealPoint(vector61,config.point[0][2],euler1,vector1)
                vector_fanye2 = GetRealPoint(vector61,config.point[1][2],euler1,vector1)
                vector_fanye3 = GetRealPoint(vector61,config.point[2][2],euler1,vector1)
                vector_fanye4 = GetRealPoint(vector61,config.point[3][2],euler1,vector1)
                vector_fanye10 = GetRealPoint(vector61,config.point[0][0],euler1,vector1)
                vector_fanye20 = GetRealPoint(vector61,config.point[1][0],euler1,vector1)
                vector_fanye30 = GetRealPoint(vector61,config.point[2][0],euler1,vector1)
                vector_fanye40 = GetRealPoint(vector61,config.point[3][0],euler1,vector1)
                vector_fanye12 = GetRealPoint(vector61,config.point[0][1],euler1,vector1)
                vector_fanye22 = GetRealPoint(vector61,config.point[1][1],euler1,vector1)
                vector_fanye32 = GetRealPoint(vector61,config.point[2][1],euler1,vector1)
                vector_fanye42 = GetRealPoint(vector61,config.point[3][1],euler1,vector1)

                # 重试时加大容差：60→100→120，适应翻页后页面翘起
                tolerance = [60, 100, 120][frequency] if frequency < 3 else 120
                if config.notice1 == 0 and config.notice2 == 0 :
                    config.action = 10
                elif config.notice1 == 1 and config.notice2 == 1 and config.notice3 == 1  and config.notice4 == 1:
                    if getattr(config, 'from_height_check', False):
                        config.action = 195
                elif config.notice1 == 1 and config.notice2 == 1  and config.notice3 == 0  and config.notice4 == 0:
                    if abs(vector_fanye3[2]-fanxianghight)<tolerance and abs(vector_fanye4[2]-fanxianghight)<tolerance:
                        config.action = 12
                elif (carton_dir == 0 and config.notice1 == 0 and config.notice2 == 1) or (carton_dir == 1 and config.notice1 == 1 and config.notice2 == 0):
                    if (carton_dir == 0 and abs(vector_fanye1[2]-fanxianghight)<tolerance) or (carton_dir == 1 and abs(vector_fanye2[2]-fanxianghight)<tolerance):
                        config.action = 205
                elif (carton_dir== 0 and config.notice1 == 1 and config.notice2 == 0) or (carton_dir == 1 and config.notice1 == 0 and config.notice2 == 1):
                    if (carton_dir == 0 and abs(vector_fanye2[2]-fanxianghight)<tolerance) or (carton_dir == 1 and abs(vector_fanye1[2]-fanxianghight)<tolerance):
                        config.action = 204
                if config.action == 203:
                    frequency += 1
                    if frequency == 3:
                        config.log.logger.info("203次判断叶片是否翻起")
                        config.action = 9999999999

                    else :
                        config.action = 202

        if config.action == 204:#刀片围绕右边缘做翻箱动作
            if getStep() == False: 
                # vector_xipan = np.array([3.82524579, 185.32992087, 310.38751022])#翻箱片偏移
                #gui6.2
                vector_xipan = np.array([ -10.70160645, 155.62001267 , 300.4370298  ])#翻箱片偏移
                #vector_xipan = np.array([6.41459874,183.64143843,308.92476951])
                vector50 = 0.5*starVector+0.5*endVector#中心点
                #vector50[1] = vector50[1] - frequency*7
                vector53 = np.array([0,Width+10,0])#旋转偏移
                vector51 = vector50 - revolve({ 'u':0, 'v':0, 'w':euler1['w']-euler0_0['w'] },vector53)
                vector56 = vector51 + 0.7*revolve({ 'u':0, 'v':0, 'w':euler1['w']-euler0_0['w'] },np.array([Lenth,0,0]))
                
                #if carton_dir == 0:
                #    vector80 = 0.5*starVector+0.5*endVector + revolve({ 'u':0, 'v':0, 'w':euler1['w']-euler0_0['w'] },vector53)
                #else:
                vector80 = 0.5*starVector+0.5*endVector - revolve({ 'u':0, 'v':0, 'w':euler1['w']-euler0_0['w'] },vector53)
                
                derW = euler1['w']-euler0_0['w']
                firstEuler = { 'u':-90, 'v':15, 'w':-90+derW}
                twiceEuler = { 'u':-90, 'v':0, 'w':-90+derW}
                kaixiangangle = 22.5
                mouldEuler = {  'u':0+kaixiangangle, 'v':0, 'w':derW }

                #使用识别出来的位置作为翻页点
                if carton_dir == 0:
                    #vector53 = revolve({ 'u':0, 'v':0, 'w':-euler1['w']+euler0_0['w'] }, vector_fanye2-vector51)
                    pianyiVector = vector_fanye22 - vector_fanye2
                    # 长边偏移改用 (Lenth-Width)*0.7, 与旋转点算法一致(不再用 Longsidecoe*Lenth)
                    pianyiOffset = pianyiVector/np.linalg.norm(pianyiVector)*(Lenth-Width)*0.7
                    vector51 = vector51 + pianyiOffset
                    vector53 = revolve({ 'u':0, 'v':0, 'w':-euler1['w']+euler0_0['w'] },vector_fanye2+ pianyiOffset-vector51)
                else:
                    #vector53 = revolve({ 'u':0, 'v':0, 'w':-euler1['w']+euler0_0['w'] }, vector_fanye1-vector51)
                    pianyiVector = vector_fanye12 - vector_fanye1
                    pianyiOffset = pianyiVector/np.linalg.norm(pianyiVector)*(Lenth-Width)*0.7
                    vector51 = vector51 + pianyiOffset
                    vector53 = revolve({ 'u':0, 'v':0, 'w':-euler1['w']+euler0_0['w'] },vector_fanye1+ pianyiOffset-vector51)

                #vector51 = vector51 + revolve({ 'u':0, 'v':0, 'w':euler1['w']-euler0_0['w'] },np.array([vector53[0],0,0]))#旋转点
                #vector53[0] = 0

                ##按照长边偏移来设定旋转点
                #vector51 = vector51 - revolve({ 'u':0, 'v':0, 'w':euler1['w']-euler0_0['w'] },np.array([ Longsidecoe*Lenth,0,0]))
                vector53_2 = vector53-np.array([0,20,0])
                config.action = 202
                derVector1 = np.array([0,25,-15])
                derVector2 = np.array([0,-25,-20])
                config.links = MouldTurnoverAction(mouldEuler,vector_xipan,vector51,vector53,vector53_2,vector56,firstEuler,twiceEuler,derW,carton_height,derVector1,derVector2)
                if config.links == False:
                    config.action = 1001
                    continue

        if config.action == 205:#刀片围绕左边缘做翻箱动作
            if getStep() == False: 
                #gui6.2
                vector_xipan = np.array([-56.70158978 , 160.63014186 , 300.40850719])
                vector50 = 0.5*starVector+0.5*endVector

                vector53 = np.array([0,-Width-10,0])#旋转偏移
                vector51 = vector50 - revolve({ 'u':0, 'v':0, 'w':euler1['w']-euler0_0['w'] },vector53)#旋转点
                vector56 = vector51 + 0.7*revolve({ 'u':0, 'v':0, 'w':euler1['w']-euler0_0['w'] },np.array([Lenth,0,0]))

                #使用识别出来的位置作为翻页点
                #if carton_dir == 0:
                #    vector53 = revolve({ 'u':0, 'v':0, 'w':-euler1['w']+euler0_0['w'] }, vector_fanye1-vector51)
                #else:
                #    vector53 = revolve({ 'u':0, 'v':0, 'w':-euler1['w']+euler0_0['w'] }, vector_fanye2-vector51)

                #vector51 = vector51 + revolve({ 'u':0, 'v':0, 'w':euler1['w']-euler0_0['w'] },np.array([vector53[0],0,0]))#旋转点
                #vector53[0] = 0

                if carton_dir == 0:
                    #vector53 = revolve({ 'u':0, 'v':0, 'w':-euler1['w']+euler0_0['w'] }, vector_fanye2-vector51)
                    pianyiVector = vector_fanye12 - vector_fanye1
                    # 长边偏移改用 (Lenth-Width)*0.7, 与旋转点算法一致(不再用 Longsidecoe*Lenth)
                    pianyiOffset = pianyiVector/np.linalg.norm(pianyiVector)*(Lenth-Width)*0.7
                    vector51 = vector51 + pianyiOffset
                    vector53 = revolve({ 'u':0, 'v':0, 'w':-euler1['w']+euler0_0['w'] },vector_fanye1+ pianyiOffset-vector51)
                else:
                    #vector53 = revolve({ 'u':0, 'v':0, 'w':-euler1['w']+euler0_0['w'] }, vector_fanye1-vector51)
                    pianyiVector = vector_fanye22 - vector_fanye2
                    pianyiOffset = pianyiVector/np.linalg.norm(pianyiVector)*(Lenth-Width)*0.7
                    vector51 = vector51 + pianyiOffset
                    vector53 = revolve({ 'u':0, 'v':0, 'w':-euler1['w']+euler0_0['w'] },vector_fanye2+ pianyiOffset-vector51)

                config.action = 202                
                vector53_2 = vector53-np.array([0,-20,0])

                derW = euler1['w']-euler0_0['w']
                firstEuler = { 'u':-90, 'v':-15, 'w':-90+derW}
                twiceEuler = { 'u':-90, 'v':0, 'w':-90+derW}
                kaixiangangle = 22.5
                mouldEuler = {  'u':0-kaixiangangle, 'v':0, 'w':derW }

                derVector1 = np.array([0,-25,-15])
                derVector2 = np.array([0,25,-20])
                config.links =  MouldTurnoverAction(mouldEuler,vector_xipan,vector51,vector53,vector53_2,vector56,firstEuler,twiceEuler,derW,carton_height,derVector1,derVector2) 
                if config.links == False:
                    config.action = 1001
                    continue
        if config.action == 12:#刀片围绕下边缘做翻箱动作
            if getStep() == False: 
                #如果一叶没有翻过去重新切左右两侧，如果两页都没有翻过去，重新识别纸箱，重新识别切缝，重新翻箱

                derW = euler1['w']-euler0_0['w']
                if carton_dir == 0:
                    firstEuler = { 'u':-90, 'v':-15, 'w':derW}
                    twiceEuler = { 'u':-90, 'v':0, 'w':derW}
                    #vector_xipan = np.array([-48.909,183.037,310.121])#翻箱片偏移
                    #gui6.2
                    vector_xipan = np.array([-50.70158978 , 165.63014186  , 300.40850719 ])#翻箱片偏移
                    euler50 = { 'u':0, 'v':0, 'w':euler1['w']}
                    vector50 = 0.5*starVector+0.5*endVector#中心点
                    vector51 = vector50 - revolve({ 'u':0, 'v':0, 'w':euler1['w']-euler0_0['w'] },np.array([Lenth,0,0]))
                    vector53 = np.array([Width+40,0,0])#旋转偏移                   
                    vector53 = revolve({ 'u':0, 'v':0, 'w':-euler1['w']+euler0_0['w'] }, vector_fanye3-vector51)
                    if rule == 1:
                        vector51 = vector51 + revolve({ 'u':0, 'v':0, 'w':euler1['w']-euler0_0['w'] },np.array([0,vector53[1],0]))#旋转点
                        vector53[1] = 0
                    else:
                        # 视觉三点顺序不保证：取相距最远的两个端点，以中点作为刀片落点（页片居中）
                        flap_mid, flap_end_a, flap_end_b = GetFlapMidPoint(vector_fanye3, vector_fanye30, vector_fanye32)
                        config.log.logger.info(f"下翻页3 端点: {flap_end_a}, {flap_end_b}, 中点: {flap_mid}")
                        vector53 = revolve({ 'u':0, 'v':0, 'w':-euler1['w']+euler0_0['w'] }, flap_mid - vector51)
                        #vector51 = vector51 - revolve({ 'u':0, 'v':0, 'w':euler1['w']-euler0_0['w'] },np.array([0,Shortsidecoe*Width,0]))#旋转点
                        #vector53[1] = 0

                if carton_dir == 1:
                    firstEuler = { 'u':-90, 'v':15, 'w':derW-180}
                    twiceEuler = { 'u':-90, 'v':0, 'w':derW-180}                    
                    # vector_xipan = np.array([3.82524579, 185.32992087, 310.38751022])#翻箱片偏移
                    #gui6.2
                    vector_xipan = np.array([ 9.30160645 , 165.63014186 , 300.40850719  ])#翻箱片偏移
                    vector50 = 0.5*starVector+0.5*endVector#中心点
                    vector51 = vector50 - revolve({ 'u':0, 'v':0, 'w':euler1['w']-euler0_0['w'] },np.array([Lenth,0,0]))
                    vector53 = np.array([Width+40,0,0])#旋转偏移
                    vector53 = revolve({ 'u':0, 'v':0, 'w':-euler1['w']+euler0_0['w'] },vector_fanye4-vector51)
                    if rule == 1:
                        vector51 = vector51 + revolve({ 'u':0, 'v':0, 'w':euler1['w']-euler0_0['w'] },np.array([0,vector53[1],0]))#旋转点
                        vector53[1] = 0
                    else:
                        # 视觉三点顺序不保证：取相距最远的两个端点，以中点作为刀片落点（页片居中）
                        flap_mid, flap_end_a, flap_end_b = GetFlapMidPoint(vector_fanye4, vector_fanye40, vector_fanye42)
                        config.log.logger.info(f"下翻页4 端点: {flap_end_a}, {flap_end_b}, 中点: {flap_mid}")
                        vector53 = revolve({ 'u':0, 'v':0, 'w':-euler1['w']+euler0_0['w'] }, flap_mid - vector51)
                        #vector51 = vector51 + revolve({ 'u':0, 'v':0, 'w':euler1['w']-euler0_0['w'] },np.array([0,Shortsidecoe*Width,0]))#旋转点
                        #vector53[1] = 0
                vector56 = vector51 
                vector53_2 = vector53-np.array([10,0,0])
             
                kaixiangangle = 22.5
                mouldEuler = {  'u':0, 'v':0-kaixiangangle, 'w':derW }  
                derVector1 = np.array([20,0,-15])  # 增加插入深度从-15到-25
                derVector2 = np.array([-20,0,-25])  # 增加插入深度从-25到-35
                config.links = MouldTurnoverAction(mouldEuler,vector_xipan,vector51,vector53,vector53_2,vector56,firstEuler,twiceEuler,derW,carton_height,derVector1,derVector2)                
                if config.links == False:
                    config.action = 1001
                    continue
                config.action = 13
                count_shang = 0  # 翻上页计数器

        if config.action == 13:#刀片围绕上边缘做翻箱动作
            if getStep() == False: 
                
                #vector_xipan = np.array([-250.988,1.971,283.315])#翻箱片偏移
                # vector_xipan = np.array([-260.37451458,    3.53112586,  291.55552622])#翻箱片偏移
                #gui6.2
                # 根据翻页次数调整a值
                count_shang += 1
                if count_shang == 1:
                    a = 10  # 第一次翻页
                elif count_shang == 2:
                    a = 15  # 第二次翻页
                else:
                    a = 20  # 第三次及以后翻页
                vector_xipan = np.array([-281.21358258 +20 +a ,   0,  294.18651677 ])
                derW = euler1['w']-euler0_0['w']
                firstEuler = { 'u':0, 'v':-90, 'w':180+derW}
                vector50 = 0.5*starVector+0.5*endVector#中心点
                vector51 = vector50 + revolve({ 'u':0, 'v':0, 'w':euler1['w']-euler0_0['w'] },np.array([Lenth,0,0]))
                vector53 = np.array([-Width-40,0,0])#旋转偏移
                if carton_dir == 0:
                    vector53 =revolve({ 'u':0, 'v':0, 'w':-euler1['w']+euler0_0['w'] }, vector_fanye4 - vector51)
                    if rule == 1:
                        vector51 = vector51 + revolve({ 'u':0, 'v':0, 'w':euler1['w']-euler0_0['w'] },np.array([0,vector53[1],0]))#旋转点
                        vector53[1] = 0
                    else:
                        # 视觉三点顺序不保证：取相距最远的两个端点，以中点作为刀片落点（页片居中）
                        flap_mid, flap_end_a, flap_end_b = GetFlapMidPoint(vector_fanye4, vector_fanye40, vector_fanye42)
                        config.log.logger.info(f"上翻页4 端点: {flap_end_a}, {flap_end_b}, 中点: {flap_mid}")
                        vector53 =revolve({ 'u':0, 'v':0, 'w':-euler1['w']+euler0_0['w'] }, flap_mid - vector51)
                        #vector51 = vector51 - revolve({ 'u':0, 'v':0, 'w':euler1['w']-euler0_0['w'] },np.array([0,Shortsidecoe*Width,0]))#旋转点
                        #vector53[1] = 0 

                if carton_dir == 1:
                    vector53 =revolve({ 'u':0, 'v':0, 'w':-euler1['w']+euler0_0['w'] }, vector_fanye3 - vector51)        
                    if rule == 1:
                        vector51 = vector51 + revolve({ 'u':0, 'v':0, 'w':euler1['w']-euler0_0['w'] },np.array([0,vector53[1],0]))#旋转点
                        vector53[1] = 0
                    else:
                        # 视觉三点顺序不保证：取相距最远的两个端点，以中点作为刀片落点（页片居中）
                        flap_mid, flap_end_a, flap_end_b = GetFlapMidPoint(vector_fanye3, vector_fanye30, vector_fanye32)
                        config.log.logger.info(f"上翻页3 端点: {flap_end_a}, {flap_end_b}, 中点: {flap_mid}")
                        vector53 =revolve({ 'u':0, 'v':0, 'w':-euler1['w']+euler0_0['w'] }, flap_mid - vector51)
                        #vector51 = vector51 + revolve({ 'u':0, 'v':0, 'w':euler1['w']-euler0_0['w'] },np.array([0,Shortsidecoe*Width,0]))#旋转点
                        #vector53[1] = 0 


                vector56 = vector51 

                twiceEuler = { 'u':0, 'v':-90, 'w':180+derW} 
                vector53_2 = vector53-np.array([-20,0,0])            
                kaixiangangle = 22.5
                mouldEuler = {  'u':0, 'v':0+kaixiangangle, 'w':derW }
                derVector1 = np.array([-20,0,-15])  # 增加插入深度从-15到-25
                derVector2 = np.array([20,0,-25])  # 增加插入深度从-25到-35
                config.links = MouldTurnoverAction(mouldEuler,vector_xipan,vector51,vector53,vector53_2,vector56,firstEuler,twiceEuler,derW,carton_height,derVector1,derVector2)
                if config.links == False:
                    config.action = 1001
                    continue        
                config.action = 14

        if config.action == 14:#识别全部翻页
            if getStep() == False:     
                poss = []
                # CS3 测试: 除第1次(不扰动)外, 全部翻页识别位 x/y/z 各随机 ±CS23_PERTURB_MM
                # vector61 在循环中不会被重算, 若直接在它上面累加会逐轮漂走(实测y漂移190mm);
                # 故先保存未扰动基准 cs23_base_pose, 每轮都从基准重新扰动
                if getattr(config, 'cs23_mode', '') == 'CS3':
                    if config.cs23_round == 0 or getattr(config, 'cs23_base_pose', None) is None:
                        config.cs23_base_pose = copy.deepcopy(vector61)
                        config.log.logger.info(f"CS3 第1次 全部翻页识别位不扰动(保存为基准): 识别位={vector61}")
                    else:
                        vector61 = copy.deepcopy(config.cs23_base_pose)
                        cs3_ident_before = copy.deepcopy(vector61)
                        dpx = random.uniform(-config.cs23_perturb_mm, config.cs23_perturb_mm)
                        dpy = random.uniform(-config.cs23_perturb_mm, config.cs23_perturb_mm)
                        dpz = random.uniform(-config.cs23_perturb_mm, config.cs23_perturb_mm)
                        vector61[0] += dpx; vector61[1] += dpy; vector61[2] += dpz
                        config.log.logger.info(f"CS3 第{config.cs23_round+1}次 全部翻页识别位扰动(±{config.cs23_perturb_mm}mm): "
                                               f"基准识别位={cs3_ident_before}, Δx={dpx:.2f} Δy={dpy:.2f} Δz={dpz:.2f}, 扰动后={vector61}")
                vector0 = copy.deepcopy(vector61)
                euler0 = copy.deepcopy(euler1)
                if carton_height == 2:
                    default_poss0 = {'x':int(-0.038*1000),'y':int(18.407*1000),'z':int(-25*1000),'u':int(-0.098*1000),'v':int(23.482*1000),'w':int(0.087*1000)}
                else:
                    default_poss0 = {'x':int(0*1000),'y':int(-1.408*1000),'z':int(-25.165*1000),'u':int(-0.082*1000),'v':int(55.569*1000),'w':int(0.046*1000)}
                # 动态生成过渡关节位置，限制x轴移动距离
                # poss.append(get_dynamic_transition_poss0(default_poss0))
                poss.append(default_poss0)
                poss.append({'x':int(vector0[0]*1000),'y':int(vector0[1]*1000),'z':int(vector0[2]*1000),'u':int(euler0['u']*1000),'v':int(euler0['v']*1000),'w':int(euler0['w']*1000)}) 

                config.setLinks.links_action10(poss)#识别翻页 
                config.links.append({'State':True, 'typeID': 16,'length': Lenth*2, 'width': Width*2,'type1': 1,'rule':rule})
                config.action = 301
                EndPos = {'x':vector0[0],'y':vector0[1],'z':vector0[2],'u':euler0['u'],'v':euler0['v'],'w':euler0['w']}  
                lastPos = copy.deepcopy(EndPos)
                config.circles = []
                frequency = 0
                #dim = Width
                #config.circles.append({'x':dim/2,'y':-dim,'z':-830,'angle':0})
                #config.circles.append({'x':dim/2,'y':0,'z':-830,'angle':0})
                #config.circles.append({'x':dim/2,'y':dim,'z':-830,'angle':0})
                #config.circles.append({'x':-dim/2,'y':-dim,'z':-830,'angle':0})
                #config.circles.append({'x':-dim/2,'y':0,'z':-830,'angle':0})
                #config.circles.append({'x':-dim/2,'y':dim,'z':-830,'angle':0})
        if config.action == 301:#判断叶片是否翻起
            if getStep() == False:  
                # CS3 测试: 只统计识别结果(notice1..4是否全为1), 循环识别, 不执行后续动作
                if getattr(config, 'cs23_mode', '') == 'CS3':
                    cs3_done = CS23RecordNotice('CS3')
                    config.action = 1000 if cs3_done else 14
                    continue
                vector_fanye1 = GetRealPoint(vector61,config.point[0][2],euler1,vector1)
                vector_fanye2 = GetRealPoint(vector61,config.point[1][2],euler1,vector1)
                vector_fanye3 = GetRealPoint(vector61,config.point[2][2],euler1,vector1)
                vector_fanye4 = GetRealPoint(vector61,config.point[3][2],euler1,vector1)
                vector_fanye10 = GetRealPoint(vector61,config.point[0][0],euler1,vector1)
                vector_fanye20 = GetRealPoint(vector61,config.point[1][0],euler1,vector1)
                vector_fanye30 = GetRealPoint(vector61,config.point[2][0],euler1,vector1)
                vector_fanye40 = GetRealPoint(vector61,config.point[3][0],euler1,vector1)
                vector_fanye12 = GetRealPoint(vector61,config.point[0][1],euler1,vector1)
                vector_fanye22 = GetRealPoint(vector61,config.point[1][1],euler1,vector1)
                vector_fanye32 = GetRealPoint(vector61,config.point[2][1],euler1,vector1)
                vector_fanye42 = GetRealPoint(vector61,config.point[3][1],euler1,vector1)
                # 重试时加大容差：60→100→120，适应翻页后页面翘起
                tolerance = [60, 100, 120][frequency] if frequency < 3 else 120
                # notice1或notice2未翻开时，跳到203处理notice1/notice2的翻页
                if config.notice1 == 0 or config.notice2 == 0:
                    config.action = 203
                elif config.notice1 == 1 and config.notice2 == 1  and config.notice3 == 1  and config.notice4 == 1:
                    if getattr(config, 'from_height_check', False):
                        config.action = 195
                    else:
                        config.action = 304
                elif config.notice1 == 1 and config.notice2 == 1  and config.notice3 == 0  and config.notice4 == 0:
                    if abs(vector_fanye3[2]-fanxianghight)<tolerance  and abs(vector_fanye4[2]-fanxianghight)<tolerance:
                        config.action = 12
                elif (carton_dir == 0 and config.notice3 == 0 and config.notice4 == 1) or (carton_dir == 1 and config.notice3 == 1 and config.notice4 == 0):
                    if (carton_dir == 0 and abs(vector_fanye3[2]-fanxianghight)<tolerance) or (carton_dir == 1 and abs(vector_fanye4[2]-fanxianghight)<tolerance):
                        config.action = 302
                elif (carton_dir == 0 and config.notice3 == 1 and config.notice4 == 0) or (carton_dir == 1 and config.notice3 == 0 and config.notice4 == 1):
                    if (carton_dir == 0 and abs(vector_fanye4[2]-fanxianghight)<tolerance) or (carton_dir == 1 and abs(vector_fanye3[2]-fanxianghight)<tolerance):
                        config.action = 13
                if config.action == 301:
                    frequency += 1
                    if frequency == 3:
                        config.log.logger.info("301次判断叶片是否翻起")
                        config.action = 9999999999
                    else :
                        config.action = 14
        if config.action == 302:#翻下页
            if getStep() == False:  
                derW = euler1['w']-euler0_0['w']
                if carton_dir == 0:
                    firstEuler = { 'u':-90, 'v':-15, 'w':derW}
                    twiceEuler = { 'u':-90, 'v':0, 'w':derW}
                    #vector_xipan = np.array([-48.909,183.037,310.121])#翻箱片偏移
                    #gui6.2
                    vector_xipan = np.array([-50.70158978 , 160.63014186  , 300.40850719 ])#翻箱片偏移
                    euler50 = { 'u':0, 'v':0, 'w':euler1['w']}
                    vector50 = 0.5*starVector+0.5*endVector#中心点
                    vector51 = vector51 = vector50 - revolve({ 'u':0, 'v':0, 'w':euler1['w']-euler0_0['w'] },np.array([Lenth,0,0]))
                    vector53 = np.array([Width+20,0,0])#旋转偏移                   
                    vector53 = revolve({ 'u':0, 'v':0, 'w':-euler1['w']+euler0_0['w'] }, vector_fanye3-vector51)
                    if rule == 1:
                        vector51 = vector51 + revolve({ 'u':0, 'v':0, 'w':euler1['w']-euler0_0['w'] },np.array([0,vector53[1],0]))#旋转点
                        vector53[1] = 0
                    else:
                        # 视觉三点顺序不保证：取相距最远的两个端点，以中点作为刀片落点（页片居中）
                        flap_mid, flap_end_a, flap_end_b = GetFlapMidPoint(vector_fanye3, vector_fanye30, vector_fanye32)
                        config.log.logger.info(f"下翻页3 端点: {flap_end_a}, {flap_end_b}, 中点: {flap_mid}")
                        vector53 = revolve({ 'u':0, 'v':0, 'w':-euler1['w']+euler0_0['w'] }, flap_mid - vector51)
                        #vector51 = vector51 - revolve({ 'u':0, 'v':0, 'w':euler1['w']-euler0_0['w'] },np.array([0,Shortsidecoe*Width,0]))#旋转点
                        #vector53[1] = 0

                if carton_dir == 1:
                    firstEuler = { 'u':-90, 'v':15, 'w':derW-180}
                    twiceEuler = { 'u':-90, 'v':0, 'w':derW-180}                    
                    # vector_xipan = np.array([3.82524579, 185.32992087, 310.38751022])#翻箱片偏移
                    #gui6.2
                    vector_xipan = np.array([ 9.30160645 , 160.63014186 , 300.40850719  ])#翻箱片偏移
                    vector50 = 0.5*starVector+0.5*endVector#中心点
                    vector51 = vector51 = vector50 - revolve({ 'u':0, 'v':0, 'w':euler1['w']-euler0_0['w'] },np.array([Lenth,0,0]))
                    vector53 = np.array([Width+20,0,0])#旋转偏移
                    vector53 = revolve({ 'u':0, 'v':0, 'w':-euler1['w']+euler0_0['w'] },vector_fanye4-vector51)

                    if rule == 1:
                        vector51 = vector51 + revolve({ 'u':0, 'v':0, 'w':euler1['w']-euler0_0['w'] },np.array([0,vector53[1],0]))#旋转点
                        vector53[1] = 0
                    else:
                        # 视觉三点顺序不保证：取相距最远的两个端点，以中点作为刀片落点（页片居中）
                        flap_mid, flap_end_a, flap_end_b = GetFlapMidPoint(vector_fanye4, vector_fanye40, vector_fanye42)
                        config.log.logger.info(f"下翻页4 端点: {flap_end_a}, {flap_end_b}, 中点: {flap_mid}")
                        vector53 = revolve({ 'u':0, 'v':0, 'w':-euler1['w']+euler0_0['w'] }, flap_mid - vector51)
                        #vector51 = vector51 + revolve({ 'u':0, 'v':0, 'w':euler1['w']-euler0_0['w'] },np.array([0,Shortsidecoe*Width,0]))#旋转点
                        #vector53[1] = 0

                
                vector56 = vector51 
                vector53_2 = vector53-np.array([20,0,0])

                kaixiangangle = 22.5
                mouldEuler = {  'u':0, 'v':0-kaixiangangle, 'w':derW }  
                derVector1 = np.array([20,0,-15])
                derVector2 = np.array([-20,0,-25])
                config.links = MouldTurnoverAction(mouldEuler,vector_xipan,vector51,vector53,vector53_2,vector56,firstEuler,twiceEuler,derW,carton_height,derVector1,derVector2)                
                if config.links == False:
                    config.action = 1001
                    continue        
                
                config.action = 14

        if config.action == 304:#识别全局纱锭
            if getStep() == False:
                if config.SPINDLE_IDENT_SOURCE == "visual":  # 调用视觉识别全局纱锭
                    config.links.append({'State':True, 'typeID': 12})
                    config.circles = []
                    config.circles_identify_count += 1  # 增加识别次数
                    config.log.logger.info(f"第{config.circles_identify_count}次识别纱锭(视觉)")
                else:  # simulate: 纱锭位置已知, 不调视觉, 按纱锭外径生成同结构数据
                    # 布局: 2列(x=±外径/2), 每列count/2行(y从-外径到+外径, 间距=外径)
                    # 顺序与视觉一致: 先两列的外侧行(±外径), 中间行(0)最后
                    od = config.spindle_od
                    half = od / 2.0
                    rows = max(int(round(real_spindle_count / 2.0)), 1)
                    ys = [(i - (rows - 1) / 2.0) * od for i in range(rows)]
                    groups = [[y for y in ys if abs(y) > 1e-6], [y for y in ys if abs(y) <= 1e-6]]
                    config.circles = []
                    for group in groups:
                        for x in (half, -half):
                            for y in group:
                                if len(config.circles) < real_spindle_count:
                                    config.circles.append({'x': round(x, 1), 'y': round(y, 1), 'z': -860, 'angle': 0})
                    config.circles_identify_count += 1  # 增加识别次数
                    config.log.logger.info(f"第{config.circles_identify_count}次识别纱锭(模拟数据,不调用视觉), 外径={od}")
                    config.log.logger.info(f"模拟全局纱锭: {config.circles}")
                #config.action = 21
                config.action = 15

        if config.action == 15:
            if getStep() == False:
                for i in range(0,len(config.circles)):
                    config.database.insert(str(current_time),config.action*1000+i,config.circles[i]['x'],config.circles[i]['y'],config.circles[i]['z'],0,0,0)
                
                detected_count = len(config.circles)
                config.log.logger.info(f"识别到{detected_count}个纱锭，真实纱锭数: {real_spindle_count}，已识别次数: {config.circles_identify_count}")

                # 识别到0个纱锭，3次都为0才回到纸箱中心高度识别
                if detected_count == 0:
                    if config.circles_identify_count < 3:
                        config.log.logger.info(f"识别到0个纱锭，第{config.circles_identify_count}次，重新识别")
                        config.action = 304
                        continue
                    else:
                        config.log.logger.info("已识别3次均为0个纱锭，回到纸箱中心高度识别")
                        config.circles_identify_count = 0
                        config.action = 196
                        continue

                # 检查是否漏识别
                if detected_count != real_spindle_count:
                    if config.circles_identify_count < 3:
                        # 漏识别且识别次数小于3次，重新识别
                        config.log.logger.info(f"纱锭漏识别，第{config.circles_identify_count}次识别不完整，重新识别")
                        config.action = 304
                        continue
                    else:
                        # 识别3次仍然不足，结束任务
                        config.log.logger.info(f"已识别3次仍不足{real_spindle_count}个纱锭，结束任务")
                        
                        config.action = 1001
                        continue

                if len(order) == len(config.circles):
                    circles2 = copy.deepcopy(config.circles)
                    for i in range(0,len(order)):
                        circles2[i] = config.circles[order[i]]                        
                    config.circles = copy.deepcopy(circles2)
                    print(f"排序后的纱锭: {config.circles}")
                if getattr(config, 'cs4_mode', False):
                    # CS4 测试: 冻结本箱纱锭列表(全局识别结果), 进入单个纱锭抓取值重复性测试(不抓取)
                    config.cs4_spindles = copy.deepcopy(config.circles)
                    config.cs4_idx = 0
                    config.cs4_round = 1
                    config.cs4_refs = []
                    config.cs4_pass_err = 0
                    config.cs4_test_count = 0
                    config.cs4_error_count = 0
                    config.log.logger.info(f"CS4 测试开始: 本箱纱锭{len(config.cs4_spindles)}个; "
                                           f"第1次遍历识别位不扰动采集每锭抓取值基准, 之后每次遍历 x/y±{config.cs4_perturb_xy}mm "
                                           f"z±{config.cs4_perturb_z}mm; 抓取值容差{config.cs4_tol}mm; 共{config.cs4_total}次遍历(每组{config.cs4_group_size}次)")
                    config.action = 18
                elif sdgs2 == 0:
                    # 放置托盘/放置位已在动作开始时识别完成, 这里不再重复识别(未识别过时兜底)
                    config.log.logger.info(f"放置托盘已在动作开始时识别, 跳过重复托盘识别(已识别={pallet_recognized_task})")
                    config.action = 18 if pallet_recognized_task else 160
                else:
                    config.action = 18    
                
        if config.action == 160:#视觉托盘识别-移动到识别点
            if getStep() == False:
                # 每次进入托盘识别: 清空上次结果, 失败后由 action 161 原地重发(最多3次)
                config.pallet_recog_ok = False
                config.pallet_recog_code = 0
                pallet_recog_fail_count = 0
                # pallet_recog_pos = np.array([-152.94, -1191, 723])
                if project['act_parameter']['endAddress'][0]['location'] == "R13":
                    # pallet_recog_pos = np.array([-152.94, 1191 * zhengfu, 723])
                    angle_1 = 0
                    zhengfu = 1
                if project['act_parameter']['endAddress'][0]['location'] == "R07" or project['act_parameter']['endAddress'][0]['location'] == "R7":
                    
                    angle_1 = 180
                    zhengfu = -1
                # 托盘识别与左右放置姿态的统一附加角度: 左右两侧同时旋转, 严格保持相差180°
                angle_offset = float(getattr(config, 'PALLET_ANGLE_OFFSET', 0))
                pallet_recog_pos = np.array([-152.94, 1191 * zhengfu, 723])
                # pallet_recog_euler = {'u': -90, 'v': 90, 'w': 0}
                pallet_recog_euler = {'u': 0, 'v': 90, 'w': 90 +angle_1 + angle_offset}
                # CS6 测试(看纱锭放置位重复性): 除第1次(不扰动)外, 托盘识别位 x/y/z 各随机 ±CS56_PERTURB_MM
                # 同时显式给出放置位世界坐标换算用的相机偏移(CS6不走看纸箱流程, 避免依赖上次任务残留的vector1)
                if getattr(config, 'cs6_mode', False):
                    vector1 = np.array([-84.233,  33.591,  455.752])
                    if config.cs56_round > 0:
                        cs6_before = copy.deepcopy(pallet_recog_pos)
                        dpx = random.uniform(-config.cs56_perturb_mm, config.cs56_perturb_mm)
                        dpy = random.uniform(-config.cs56_perturb_mm, config.cs56_perturb_mm)
                        dpz = random.uniform(-config.cs56_perturb_mm, config.cs56_perturb_mm)
                        pallet_recog_pos[0] += dpx; pallet_recog_pos[1] += dpy; pallet_recog_pos[2] += dpz
                        config.log.logger.info(f"CS6 第{config.cs56_round+1}次 托盘识别位扰动(±{config.cs56_perturb_mm}mm): "
                                               f"原识别位={cs6_before}, Δx={dpx:.2f} Δy={dpy:.2f} Δz={dpz:.2f}, 扰动后={pallet_recog_pos}")
                    else:
                        config.log.logger.info(f"CS6 第1次 托盘识别位不扰动: 识别位={pallet_recog_pos}, euler={pallet_recog_euler}")
                # pallet_recog_euler = {'u': 0, 'v': 90, 'w': 90}
                vector_temp = copy.deepcopy(pallet_recog_pos)
                vector_temp[2] = 1050
                links = IdentificationAction1(pallet_recog_pos, pallet_recog_euler, vector_temp[2])
                config.links = IdentificationCmd1(links, 19)
                config.pallet_recog_cam_pos = pallet_recog_pos
                config.pallet_recog_cam_euler = pallet_recog_euler
                config.log.logger.info(f"托盘识别: 移动到识别点 x={pallet_recog_pos[0]}, y={pallet_recog_pos[1]}, z={pallet_recog_pos[2]}")
                # input(111111)
                config.action = 161

        if config.action == 161:#视觉托盘识别结果+左侧放置位识别
            if getStep() == False:
                # 放置托盘在位判定: 连续3次识别失败 -> 1003 报警并结束当前任务
                if not config.pallet_recog_ok:
                    pallet_recog_fail_count += 1
                    if pallet_recog_fail_count < 3:
                        config.log.logger.warning(f"放置托盘识别失败(视觉码={config.pallet_recog_code})，"
                                                  f"原地重新下发识别 第{pallet_recog_fail_count}/3 次")
                        config.links = IdentificationCmd1([], 19)   # 原地重发托盘识别, 不移动
                        continue
                    _add_alarm("error", "1003", "无可用放置托盘",
                               describe="连续3次未识别到放置托盘",
                               method="检查放置托盘是否放置到位、是否在视觉视野内，补充放置托盘后重新下发任务",
                               reason=f"放置托盘识别连续失败3次(视觉返回码={config.pallet_recog_code})")
                    _set_task_error(1003, "No placement pallet")
                    pallet_recog_fail_count = 0
                    config.log.logger.error(f"连续3次未识别到放置托盘(视觉码={config.pallet_recog_code})，任务结束")
                    config.action = 1001
                    continue
                pallet_recog_fail_count = 0
                _clear_alarm("1003")   # 本次识别到托盘, 清除历史"无可用放置托盘"报警
                # vector1 = np.array([-91.291,  35.325, 463.056])#视觉托盘识别点第一个是z
                vector11 = np.array([100,  80, 400 ])
                # vector1 = np.array([100,  100, 410])
                # vector1 = np.array([100,  0, 500])
                pallet = config.palletcenter
                pallet_vision = np.array([pallet['x'], pallet['y'], pallet['z']])
                gudin = -1125.5
                config.pallet_recog_cam_height = pallet_recog_pos[2]  + gudin + 315 +Hight
                config.log.logger.info(f"托盘识别: 识别点高度={pallet_recog_pos[2]}, 视觉高度={pallet['z']}, 315={315}, 纸锭高度={Hight}, 放置高度={config.pallet_recog_cam_height}")
                pallet_world = GetRealPoint(config.pallet_recog_cam_pos, pallet_vision, 
                                           config.pallet_recog_cam_euler, vector11, use_w_calib=False)  # 托盘识别用专用偏移vector11, 不走w分档
                config.log.logger.info(f"托盘中心: 视觉坐标={pallet_vision}, 世界坐标={pallet_world}")
                
                camera_height = 890
                # placement_cam_euler = {'u': -90, 'v': 90, 'w': pallet['w'] - 90}
                placement_cam_euler = {'u': 0, 'v': 90, 'w': pallet['w'] + angle_1 + angle_offset}
                # if 90<placement_cam_euler['w'] <= 180:
                #     placement_cam_euler['w'] = 181



                # placement_cam_euler = {'u': 0, 'v': 90, 'w':   181}
                # placement_cam_euler = {'u': 0, 'v': 90, 'w': config.pallet_recog_cam_euler['w'] + pallet['w'] - 90}
                # placement_cam_euler = {'u': -180, 'v': 90, 'w': 0}
                # input(f"左侧放置位识别: 相机euler={placement_cam_euler['w']}")
                camera_pos = np.array([pallet_world[0], pallet_world[1], camera_height])
                
                vector_temp = copy.deepcopy(camera_pos)
                vector_temp[2] = vector_temp[2] 
                # # 使用直线运动移动到识别点
                # targetPoint = {'x': camera_pos[0], 'y': camera_pos[1], 'z': camera_pos[2],
                #                'u': placement_cam_euler['u'], 'v': placement_cam_euler['v'], 'w': placement_cam_euler['w']}
                # config.setLinks.Straight_line_Motion(targetPoint, speed=config.speed)
                links = IdentificationAction2(camera_pos, placement_cam_euler, vector_temp[2])
                if links == False:
                    config.action = 1001
                    continue
                links.append({'State': True, 'typeID': 15, 'placementLR': 1})
                config.links = links
                config.cam_pos_left = camera_pos
                config.cam_euler_left = placement_cam_euler
                config.log.logger.info(f"左侧放置位识别: 相机位置={camera_pos}, euler={placement_cam_euler}")
                config.jiehao = True
                # input(111111)
                # config.action = 162
                config.action = 164

        if config.action == 162:#左侧到右侧过渡位姿（避免180°跳变限位）
            if getStep() == False:
                # 先旋转90°作为过渡，避免直接180°跳变触发限位
                transition_euler = config.pallet_recog_cam_euler.copy()
                # transition_euler = {'u': 0, 'v': 90, 'w': 0 + angle_1}
                # transition_euler = {'u': -180, 'v': 90, 'w': 0}
                # links = IdentificationAction1(config.cam_pos_left, transition_euler, config.cam_pos_left[2])
                links = IdentificationAction2(config.cam_pos_left, transition_euler, config.cam_pos_left[2] )
                config.links = links
                config.log.logger.info(f"过渡位姿: euler={transition_euler}")
                # if config.jiehao == True:
                #     config.action = 163
                # else:
                config.action = 164

        if config.action == 163:#左侧结果+右侧放置位识别
            if getStep() == False:
                config.left_positions = config.temp_putPos[:]
                config.log.logger.info(f"左侧放置位结果: {config.left_positions}")
                # vector1 = np.array([100,  100, 400])
                vector22_2 = np.array([100,  0, 500])
                pallet = config.palletcenter
                pallet_vision = np.array([pallet['x'], pallet['y'], pallet['z']])
                pallet_world = GetRealPoint(config.pallet_recog_cam_pos, pallet_vision,
                                           config.pallet_recog_cam_euler, vector22_2, use_w_calib=False)  # 托盘识别用专用偏移vector22_2, 不走w分档
                
                camera_height = 890
                placement_cam_euler = {'u': 0, 'v': 90, 'w': pallet['w'] +  180 - angle_1 + angle_offset}
                # if placement_cam_euler['w'] >= 180:
                #     placement_cam_euler['w'] = 180
                # placement_cam_euler = {'u': 0, 'v': 90, 'w': config.pallet_recog_cam_euler['w'] + pallet['w'] + 90}
                # input(f"右侧放置位识别: 相机euler={placement_cam_euler['w']}")
                #识别位加50mm
                camera_pos = np.array([pallet_world[0] +50 * zhengfu, pallet_world[1], camera_height])
                
                vector_temp = copy.deepcopy(camera_pos)
                vector_temp[2] = vector_temp[2]
                links = IdentificationAction2(camera_pos, placement_cam_euler, vector_temp[2])
                if links == False:
                    config.action = 1001
                    continue
                
                links.append({'State': True, 'typeID': 15, 'placementLR': 0})
                config.links = links
                config.cam_pos_right = camera_pos
                config.cam_euler_right = placement_cam_euler
                config.log.logger.info(f"右侧放置位识别: 相机位置={camera_pos}, euler={placement_cam_euler}")
                config.jiehao = False
                # input(222222)
                # config.action = 162
                config.action = 164

        if config.action == 164:#右侧结果+合并放置位置
            if getStep() == False:
                if getattr(config, 'full_pallet_region', 0):
                    # 整托盘单次识别: 本次识别结果直接作为全部左右合并结果，不再做右侧二次识别
                    config.left_positions = config.temp_putPos[:]
                    config.right_positions = []
                else:
                    config.right_positions = config.temp_putPos[:]
                    config.log.logger.info(f"右侧放置位结果: {config.right_positions}")
                
                pos_mren.clear()
                
                # 使用标准相机偏移，与纱锭识别保持一致
                #gui6.2
                # vector1 = np.array([-91.291,  35.325, 463.056])  # 相机偏移
                # vector1 = np.array([-132.465,  37.636,  463.242])
                # 左侧放置位置转换为世界坐标
                for i, pos in enumerate(config.left_positions):
                    # 视觉坐标直接使用原始值 [x, y, z, px, py]
                    vision_pos = np.array([pos[0], pos[1], pos[2]])
                    # GetRealPoint 将视觉坐标转换为纱锭中心的世界坐标
                    world_pos = GetRealPoint(config.cam_pos_left, vision_pos, config.cam_euler_left, vector1, use_w_calib=False)  # 放置位识别w任意(pallet.w+{0,180}), 不走w分档
                    
                    # 修正z高度为托盘表面
                    # world_pos[2] = config.pallet_recog_cam_height
                    
                    pos_mren.append(world_pos)
                    putPos_count = len(pos_mren)
                    config.log.logger.info(f"左侧放置位{i+1}: 视觉坐标={pos}, 世界坐标={world_pos}")
                
                # 右侧放置位置转换为世界坐标
                if not getattr(config, 'full_pallet_region', 0):
                    for i, pos in enumerate(config.right_positions):
                        vision_pos = np.array([pos[0], pos[1], pos[2]])
                        world_pos = GetRealPoint(config.cam_pos_right, vision_pos, config.cam_euler_right, vector1, use_w_calib=False)  # 放置位识别w任意(pallet.w+{0,180}), 不走w分档
                        # world_pos[2] = config.pallet_recog_cam_height
                        
                        pos_mren.append(world_pos)
                        config.log.logger.info(f"右侧放置位{i+1}: 视觉坐标={pos}, 世界坐标={world_pos}")
                
                config.log.logger.info(f"视觉放置位置总数: {len(pos_mren)}, 坐标: {pos_mren}")
                # 托盘去除指定放置位(如DF43503Z只放28锭): 按"每侧倒数序号"定位, 1=该侧最后一个放置位
                # 依据该侧实际返回数量取倒数, 与列表是否因有纱锭而变短无关; 单条越界仅跳过该条并告警
                if getattr(config, 'full_pallet_region', 0) and len(config.full_pallet_remove) > 0:
                    pop_idx = sorted([p - 1 for p in config.full_pallet_remove if 1 <= p <= len(pos_mren)], reverse=True)
                    removed = [pos_mren.pop(p) for p in pop_idx]
                    config.log.logger.info(f"整托盘放置位去除: 序号{config.full_pallet_remove}, 实际去除{len(removed)}个, 总剩余{len(pos_mren)}个, 去除坐标={removed}")
                elif len(put_remove_index_left) > 0 or len(put_remove_index_right) > 0:
                    left_len = putPos_count                # 此刻 = 左侧实际位置个数
                    right_len = len(pos_mren) - left_len   # 右侧实际位置个数
                    pop_idx = []
                    for k in put_remove_index_left:
                        if 1 <= k <= left_len:
                            pop_idx.append(left_len - k)                 # 左侧倒数第k个(0-based)
                        else:
                            config.log.logger.warning(f"左侧去除序号{k}超出左侧实际数量{left_len}, 跳过该条")
                    for k in put_remove_index_right:
                        if 1 <= k <= right_len:
                            pop_idx.append(left_len + right_len - k)     # 右侧倒数第k个(0-based)
                        else:
                            config.log.logger.warning(f"右侧去除序号{k}超出右侧实际数量{right_len}, 跳过该条")
                    pop_idx = sorted(set(pop_idx), reverse=True)
                    removed_left = sum(1 for p in pop_idx if p < left_len)
                    removed = [pos_mren.pop(p) for p in pop_idx]
                    # 同步左右分界: 左侧实际剩余个数, 供后续左右相机姿态(w)判断使用
                    putPos_count -= removed_left
                    config.log.logger.info(f"托盘放置位去除(每侧倒数序号): 左{put_remove_index_left}/右{put_remove_index_right}, 左侧{left_len}个右侧{right_len}个, 实际去除{len(removed)}个(左侧{removed_left}个), 左侧剩余{putPos_count}个, 总剩余{len(pos_mren)}个, 去除坐标={removed}")
                config.fznumber = len(pos_mren)
                if getattr(config, 'full_pallet_region', 0):
                    # 整托盘识别时左右姿态判断统一按左半区处理；如后续出现分界姿态，可在此按实际托盘中心拆分
                    putPos_count = len(pos_mren)
                # 保存用于测试
                config.putPos_world = pos_mren[:]
                config.putPos_index = 0
                
                # CS6 测试(看纱锭放置位重复性): 放置位与基准比较(个数一致 + 每点最近邻偏差<=容差), 循环识别, 不执行后续动作
                if getattr(config, 'cs6_mode', False):
                    cs6_tol = config.cs56_tol
                    cur_pos = [np.array([p[0], p[1], p[2]]) for p in pos_mren]
                    if config.cs6_ref is None:
                        config.cs6_ref = [copy.deepcopy(p) for p in cur_pos]
                        cs6_err = None
                        cs6_detail = f"基准采集(托盘识别位不扰动): 放置位{len(cur_pos)}个, 坐标={[list(np.round(p,2)) for p in cur_pos]}"
                    elif len(cur_pos) != len(config.cs6_ref):
                        cs6_err = True
                        cs6_detail = (f"放置位个数不一致: 基准{len(config.cs6_ref)}个, 本次{len(cur_pos)}个; "
                                      f"本次坐标={[list(np.round(p,2)) for p in cur_pos]}")
                    else:
                        worst = 0.0
                        worst_i = 1
                        for i, p in enumerate(cur_pos):
                            d = min(float(((p[0]-r[0])**2+(p[1]-r[1])**2+(p[2]-r[2])**2)**0.5) for r in config.cs6_ref) / 1000.0
                            if d > worst:
                                worst, worst_i = d, i + 1
                        cs6_err = bool(worst > cs6_tol)
                        cs6_detail = (f"放置位{len(cur_pos)}个(个数与基准一致), 最大偏差={worst:.2f}mm(第{worst_i}个) (容差{cs6_tol}mm); "
                                      f"本次坐标={[list(np.round(p,2)) for p in cur_pos]}")
                    config.action = 1000 if CS56Record('CS6', cs6_err, cs6_detail) else 160
                    continue
                # 放置托盘与左右放置位识别完成: 标记本任务已识别, 后续不再重复识别托盘
                pallet_recognized_task = True
                if pallet_cycle_from_action1:
                    pallet_cycle_from_action1 = False
                    config.action = 1   # 由动作1发起的托盘检查, 完成后回到看纸箱继续
                else:
                    # 新任务入口(160)直接过来的, 保持原流程(继续取余料/抓空箱)
                    config.action = 18
        
        # 测试模式：逐个移动到放置点位（用于验证点位是否正确）
        if config.action == 165:#逐个测试放置点位
            if getStep() == False:
                if config.putPos_index < len(config.putPos_world):
                    target_pos = config.putPos_world[config.putPos_index]
                    
                    config.log.logger.info(f"放置左个数:={putPos_count}")
                    if config.putPos_index < putPos_count:
                        if  -1400 < target_pos[1] < 1250:
                            euler_putVis = copy.deepcopy(config.cam_euler_left)
                            # clamp_T = np.array([314.6360173, 4.62224229, 319.45580293])  # 夹取点偏移
                            #gui6.2
                            clamp_T = np.array([270.82039642, 4.62224229, 324.26128874])  # 夹取点偏移
                            clamp_point = GetThePinchPoint(target_pos, euler_putVis, clamp_T)
                            clamp_point[2] = config.pallet_recog_cam_height
                            input(111111111)
                        else:
                            euler_putVis = copy.deepcopy(config.cam_euler_left)
                            euler_putVis['w'] = euler_putVis['w'] + 90
                            # clamp_T = np.array([314.6360173, 4.62224229, 319.45580293])  # 夹取点偏移
                            #gui6.2
                            clamp_T = np.array([270.82039642, 4.62224229, 324.26128874])  # 夹取点偏移
                            clamp_point = GetThePinchPoint(target_pos, euler_putVis, clamp_T)
                            clamp_point[2] = config.pallet_recog_cam_height
                            input(222222222)
                    else:
                        if  -1400 < target_pos[1] < 1250:
                            euler_putVis = copy.deepcopy(config.cam_euler_right)
                            # clamp_T = np.array([314.6360173, 4.62224229, 319.45580293])  # 夹取点偏移
                            #gui6.2
                            clamp_T = np.array([270.82039642, 4.62224229, 324.26128874])  # 夹取点偏移
                            clamp_point = GetThePinchPoint(target_pos, euler_putVis, clamp_T)
                            clamp_point[2] = config.pallet_recog_cam_height
                            input(333333333)
                        else:
                            euler_putVis = copy.deepcopy(config.cam_euler_right)
                            euler_putVis['w'] = euler_putVis['w'] - 90
                            # clamp_T = np.array([314.6360173, 4.62224229, 319.45580293])  # 夹取点偏移
                            #gui6.2
                            clamp_T = np.array([270.82039642, 4.62224229, 324.26128874])  # 夹取点偏移
                            clamp_point = GetThePinchPoint(target_pos, euler_putVis, clamp_T)
                            clamp_point[2] = config.pallet_recog_cam_height
                            input(444444444)
                    
                    config.log.logger.info(f"测试放置位{config.putPos_index+1}/{len(config.putPos_world)}: {target_pos}")
                    print(f"=== 测试放置位 {config.putPos_index+1}/{len(config.putPos_world)} ===")
                    print(f"目标坐标: x={target_pos[0]:.2f}, y={target_pos[1]:.2f}, z={target_pos[2]:.2f}")
                    print(f"夹取点: x={clamp_point[0]:.2f}, y={clamp_point[1]:.2f}, z={clamp_point[2]:.2f}")
                    print(f"目标姿态: u={euler_putVis['u']}, v={euler_putVis['v']}, w={euler_putVis['w']}")
                    input("按回车键移动到该点位，或按Ctrl+C退出测试...")
                    
                    # 使用逆解到达目标点位
                    EndPos = {'x': clamp_point[0], 'y': clamp_point[1], 'z': clamp_point[2],
                              'u': euler_putVis['u'], 'v': euler_putVis['v'], 'w': euler_putVis['w']}
                    
                    links = IdentificationAction1(clamp_point, euler_putVis, 500)
                    config.links = links
                    config.putPos_index += 1
                else:
                    config.log.logger.info("所有放置点位测试完成")
                    print("=== 所有放置点位测试完成 ===")
                    # config.action = 16  # 返回正常流程
                    config.action = 18  # 返回正常流程

        if config.action == 16:#识别放置点位
            if getStep() == False:
                if (len(config.circles) > 0 ) and (len(pos_mren) > 0) and sdgs < 12:                    
                    poss = []
                    if (pos_mren[sdgs][1]>0):
                        euler_putVis = { 'u':0, 'v':90, 'w':90 }
                    else:
                        euler_putVis = { 'u':0, 'v':90, 'w':-90 }     
                    vector20 = pos_mren[sdgs]+revolve(euler_putVis,np.array([285,6.5,315])) - revolve(euler_putVis,np.array([-860,31,440]))
                    # print(vector20)

                    hight = max(1100 - (2-carton_height)*Hight,700)
                    print(f"过渡高度: {hight}")
                    startPos = copy.deepcopy(config.currentPos)
                    EndPos = {'x':vector20[0],'y':vector20[1],'z':vector20[2],'u':euler_putVis['u'],'v':euler_putVis['v'],'w':euler_putVis['w']}                     
                    trans,poss_arm = route_planning(startPos,EndPos,hight)
                    lastPos = copy.deepcopy(EndPos)
                    poss = copy.deepcopy(poss_arm)
                    count = len(poss_arm)
                    for i in range(0,7-count):
                        poss.append(poss_arm[count-1])                       
                    poss.append({'x':int(vector20[0]*1000),'y':int(vector20[1]*1000),'z':int(600*1000),'u':int(euler_putVis['u']*1000),'v':int(euler_putVis['v']*1000),'w':int(euler_putVis['w']*1000)})
                    config.links = config.setLinks.links_action22(poss)
                    config.links.append({'State':True, 'typeID': 14})
                    config.action = 17   
                else:
                    config.action = 100
                    print("放置位置已满")

        if config.action == 17:#识别放置点，若上方有东西改放置位置
            if getStep() == False: 
                if config.hight > 1500:
                   sdgs+=6
                   config.action = 16
                else:
                   config.action = 18
                   xuhao = 0

        if config.action == 18:#识别单个纱锭
            if getStep() == False:
                # CS4 测试: 按冻结的纱锭列表逐个识别(不抓取), 识别位按遍历轮次做扰动
                if getattr(config, 'cs4_mode', False):
                    if config.cs4_idx >= len(config.cs4_spindles):
                        config.action = 1000
                        continue
                    cs4_sp = config.cs4_spindles[config.cs4_idx]
                    hight = max(1100 - (2-carton_height)*Hight,700)
                    vector1 = np.array([-84.233,  33.591,  455.752])#相机偏移 2026-10-07
                    vector2 = np.array([cs4_sp['x'], cs4_sp['y'], cs4_sp['z']])
                    euler0_18 = copy.deepcopy(euler0)
                    if carton_dir == 0 and cs4_sp['y'] <= -100:
                        euler0_18['w'] = euler0_18['w'] - 90
                    if carton_dir == 1 and cs4_sp['y'] >= 100:
                        euler0_18['w'] = euler0_18['w'] + 90
                    # 与纱锭抓放口径一致: 固定使用 w=+90 标定(不走w分档)
                    real_point = GetRealPoint(vector0,vector2,euler0,CAM_T_W90,use_w_calib=False)
                    twice_ident_point = GetTwiceIdentPoint(real_point,CAM_T_W90,euler0_18,400,use_w_calib=False)
                    vector4 = copy.deepcopy(twice_ident_point)
                    vector4[2] = vector0[2] -360
                    if config.cs4_round > 1:
                        cs4_before = copy.deepcopy(vector4)
                        dpx = random.uniform(-config.cs4_perturb_xy, config.cs4_perturb_xy)
                        dpy = random.uniform(-config.cs4_perturb_xy, config.cs4_perturb_xy)
                        dpz = random.uniform(-config.cs4_perturb_z, config.cs4_perturb_z)
                        vector4[0] += dpx; vector4[1] += dpy; vector4[2] += dpz
                        config.log.logger.info(f"CS4 第{config.cs4_round}次遍历 纱锭{config.cs4_idx+1} 识别位扰动: "
                                               f"原识别位={cs4_before}, Δx={dpx:.2f} Δy={dpy:.2f} Δz={dpz:.2f}, "
                                               f"扰动后={vector4}, 纱锭位置={vector2}")
                    else:
                        config.log.logger.info(f"CS4 基准遍历 纱锭{config.cs4_idx+1} 识别位不扰动: 识别位={vector4}, 纱锭位置={vector2}")
                    # CS4门型过渡高度: 首次识别沿用原高度(从箱中心高度过来), 之后用当前识别点高度,
                    # 避免每次识别都升降到1100再下来, 上下起伏过大
                    if not (config.cs4_round == 1 and config.cs4_idx == 0):
                        hight = vector4[2]
                    config.log.logger.info(f"CS4 纱锭{config.cs4_idx+1} 识别门型过渡高度={hight:.1f}mm (识别点z={vector4[2]:.1f}mm)")
                    links = IdentificationAction1(vector4,euler0_18, hight)
                    if links is False:
                        config.log.logger.warning(f"CS4 纱锭{config.cs4_idx+1} 识别位轨迹超限, 跳过该锭并记为错误")
                        config.action = CS4RecordAndAdvance(None, skipped=True)
                        continue
                    config.links = IdentificationCmd1(links,13)
                    config.action = 19
                    continue
                # 纱锭抓放动作已完成，夹爪已放开，清除抓取状态
                config.holding = ''
                config.holding_start = None
                if len(config.circles) > 0 :     
                    if sdgs1 == sdgs2 :
                        config.action = 1000
                        rcs.act_status = 4
                        rcs2.act_status = 4
                        rcs.arm_status = 0
                        rcs2.arm_status = 0
                        rcs.CurrentStatus = "Idle"
                        config.boxfull = False

                        # input("完成所有放置")
                        continue
                        # print("放置位置已满")
                    else:    
                        hight = max(1100 - (2-carton_height)*Hight,700)
                        print(f"过渡高度: {hight}")

                        #vector1 = np.array([-85.718,33.191,462.78])#相机偏移
                        # vector1 = np.array([-91.291,  35.325, 463.056])#相机偏移
                        # vector1 = np.array([-132.465,  37.636,  463.242])#相机偏移 旧标定
                        vector1 = np.array([-84.233,  33.591,  455.752])#相机偏移 2026-10-07
                        # vector1 = np.array([-79.663,  30.927,  461.2])#相机偏移 2026-09-27重新标定
                        # 旧值: np.array([-135.503,  37.12,  474.793])
                        vector2 = np.array([config.circles[0]['x'],config.circles[0]['y'],config.circles[0]['z']])
                        euler0_18 = copy.deepcopy(euler0)
                        config.log.logger.info(f"config.circles[0]['y'] = {config.circles[0]['y']},")
                        if carton_dir == 0 and config.circles[0]['y'] <= -100:
                            
                            euler0_18['w'] = euler0_18['w'] -90
                            config.log.logger.info(f"左侧纸箱，旋转90度")
                        if carton_dir == 1 and config.circles[0]['y'] >= 100:
                            # euler0_18 = copy.deepcopy(euler0)
                            euler0_18['w'] = euler0_18['w'] +90
                            config.log.logger.info(f"右侧纸箱，旋转90度")
                        
                        # 与纱锭抓放口径一致: 固定使用 w=+90 标定(不走w分档)
                        real_point = GetRealPoint(vector0,vector2,euler0,CAM_T_W90,use_w_calib=False)
                        twice_ident_point = GetTwiceIdentPoint(real_point,CAM_T_W90,euler0_18,400,use_w_calib=False)
                        vector4 = copy.deepcopy(twice_ident_point)
                        vector4[2] = vector0[2] -360
                        # input(11111111)
                        # links = IdentificationAction1(vector4,euler0, hight) 
                        links = IdentificationAction1(vector4,euler0_18, hight) 
                        config.links = IdentificationCmd1(links,13) 
                        config.circles.remove(config.circles[0])
                        config.action = 19
                    # if sdgs1 == sdgs2 :
                    #     config.action = 100
                    # else :
                    #     config.action = 19
                else:    
                    # euler83 = { 'u':0, 'v':90, 'w':0+derW }

                    # twice_ident_point = GetTwiceIdentPoint(vector80,vector1,euler83,500)
                    # vector82 = copy.deepcopy(twice_ident_point)
                    # links = IdentificationAction1(vector82,euler83, hight) 
                    # config.links = IdentificationCmd3(links,17,Lenth*2,Width*2)
                    config.action = 195

        if config.action == 19:#纱锭抓放动作
            if getStep() == False:
                # CS4 测试: 计算该纱锭抓取值并与基准比较(不抓取), 然后进入下一个纱锭
                if getattr(config, 'cs4_mode', False):
                    if config.single_spindle_error != 0 or config.circle['z'] == 0:
                        config.log.logger.warning(f"CS4 纱锭{config.cs4_idx+1} 单个纱锭识别异常"
                                                  f"(异常码={config.single_spindle_error}, circle={config.circle}), 记为错误")
                        config.single_spindle_error = 0
                        config.action = CS4RecordAndAdvance(None, skipped=True)
                        continue
                    euler10_19 = copy.deepcopy(euler0_18)
                    euler10 = copy.deepcopy(euler10_19)
                    vector13 = np.array([config.circle['x'],config.circle['y'],config.circle['z']])
                    # 纱锭夹取偏移(与正常抓取一致, 保证抓取值口径相同)
                    vector12 = np.array([45 +260 - getattr(config, 'surface_gap', 10), -3.68 + 10, 312.26128874 -10])
                    # 纱锭抓放: 固定使用 w=+90 标定(不走w分档), 保证抓取值口径稳定
                    real_point = GetRealPoint(vector4,vector13,euler10_19,CAM_T_W90,use_w_calib=False)
                    clamp_point = GetThePinchPoint(real_point,euler10,vector12)
                    vector16 = copy.deepcopy(clamp_point)
                    if config.cs4_idx >= 4:
                        vector16[2] -= 10   # 中间纱锭(第5、6个)额外下降10mm, 与正常抓取一致
                    config.log.logger.info(f"CS4 第{config.cs4_round}次遍历 纱锭{config.cs4_idx+1} 抓取值 vector16={vector16} "
                                           f"(识别到的单锭位置={config.circle})")
                    config.action = CS4RecordAndAdvance(vector16)
                    continue

                # 单个纱锭识别异常检测(1001:未检测到单个纱锭 1002:纱锭倒伏)，报警并结束当前任务
                if config.single_spindle_error != 0:
                    err_code = config.single_spindle_error
                    if err_code == 1001:
                        err_desc = "未检测到单个纱锭"
                    elif err_code == 1002:
                        err_desc = "纱锭倒伏"
                    else:
                        err_desc = f"识别异常码{err_code}"
                    _add_alarm("error", "1033", "单个纱锭识别异常",
                               describe=f"单个纱锭识别异常: {err_desc}",
                               method="检查纸箱内纱锭状态，扶正倒伏纱锭或补充纱锭后重新下发任务",
                               reason=f"视觉上报单个纱锭识别异常码{err_code}")
                    _set_task_error(1033, "Single spindle recognition failed")
                    config.single_spindle_error = 0
                    config.log.logger.error(f"单个纱锭识别异常({err_code}): {err_desc}，任务结束")
                    config.action = 1001
                    continue

                if config.circle['z'] != 0:
                    euler10_19 = copy.deepcopy(euler0_18)
                    # euler10 =  copy.deepcopy(euler1)
                    euler10 =  copy.deepcopy(euler10_19)
                    vector13 = np.array([config.circle['x'],config.circle['y'],config.circle['z']])
                    #vector12 =  np.array([272,12,323])#[297.50410206,   0.72790701, 303.92396606] 
                    # vector12 =  np.array([275 +10 ,-3.68,307.7  ]) 
                    # [267.72372349,   8.05363711, 314.87578845]
                    # 纱锭夹取偏移 x = 260 - 纱锭与纸皮表面间距(按纸箱型号建表在 GetParameter)
                    vector12 = np.array([55 +260 - getattr(config, 'surface_gap', 10), -3.68 + 10, 312.26128874 -10]) 

                    # 纱锭抓放: 固定使用 w=+90 标定(不走w分档), 保证抓取值口径稳定
                    real_point = GetRealPoint(vector4,vector13,euler10_19,CAM_T_W90,use_w_calib=False)
                    clamp_point = GetThePinchPoint(real_point,euler10,vector12)
                    # input(f"clamp_point = {clamp_point}")
                    vector16 = copy.deepcopy(clamp_point)
                    # 根据纱锭在纸箱中的位置调整夹取深度
                    # 第5、6个纱锭（中间位置）需要额外下降补偿
                    
                    # input(f"vector16 = {vector16}")
                    if zxgs >= 4:
                        vector16[2] -= 10  # 中间纱锭额外下降8mm
                        config.log.logger.info(f"第{zxgs+1}个纱锭(中间位置)，夹取点额外下降8mm: {vector16[2]:.1f}mm")
                    # if (pos_mren[sdgs][1]>0):
                    #     euler_putVis = { 'u':0, 'v':90, 'w':90 }
                    # else:
                    #     euler_putVis = { 'u':0, 'v':90, 'w':-90 }  
                    config.log.logger.info(f"vector16 = {vector16}") 
                    config.log.logger.info(f"放置左个数:={putPos_count}")
                    # input("请确认放置位置")
                    # if config.putPos_index < putPos_count:
                    #     if pos_mren[sdgs][1] < 1250:
                            
                    #         euler_putVis = copy.deepcopy(config.cam_euler_left)  
                    #         # input(111111111)
                    #     else:
                    #         pos_mren[sdgs][0] = pos_mren[sdgs][0] + 270
                    #         pos_mren[sdgs][1] = pos_mren[sdgs][1] - 300
                    #         euler_putVis = copy.deepcopy(config.cam_euler_left)
                    #         euler_putVis['w'] = euler_putVis['w'] + 90
                    #         # input(222222222)
                    # else:
                    #     if pos_mren[sdgs][1] < 1250:
                    #         euler_putVis = copy.deepcopy(config.cam_euler_right)
                    #         # input(333333333)
                    #     else:
                    #         pos_mren[sdgs][0] = pos_mren[sdgs][0] - 300
                    #         pos_mren[sdgs][1] = pos_mren[sdgs][1] - 300
                    #         euler_putVis = copy.deepcopy(config.cam_euler_right)
                    #         euler_putVis['w'] = euler_putVis['w'] - 90
                    #         # input(444444444)
                    config.log.logger.info(f"放置左个数:={putPos_count}")
                    if config.putPos_index < putPos_count:
                        if  -1400 < pos_mren[sdgs][1] < 1250:
                            euler_putVis = copy.deepcopy(config.cam_euler_left)
                            # clamp_T = np.array([314.6360173, 4.62224229, 319.45580293])  # 夹取点偏移
                            #gui6.2
                            # clamp_T = np.array([270.82039642, 4.62224229, 324.26128874])  # 夹取点偏移
                            clamp_T = np.array([314.29237485 ,   0, 301.24587833]) 
                            clamp_point = GetThePinchPoint(pos_mren[sdgs], euler_putVis, clamp_T)
                            clamp_point[2] = config.pallet_recog_cam_height
                            # input(111111111)
                        else:
                            euler_putVis = copy.deepcopy(config.cam_euler_left)
                            euler_putVis['w'] = euler_putVis['w'] + 90
                            # clamp_T = np.array([314.6360173, 4.62224229, 319.45580293])  # 夹取点偏移
                            #gui6.2
                            # clamp_T = np.array([270.82039642, 4.62224229, 324.26128874])  # 夹取点偏移
                            clamp_T = np.array([314.29237485 ,  0, 301.24587833]) 
                            clamp_point = GetThePinchPoint(pos_mren[sdgs], euler_putVis, clamp_T)
                            clamp_point[2] = config.pallet_recog_cam_height
                            # input(222222222)
                    else:
                        if  -1400 < pos_mren[sdgs][1] < 1250:
                            euler_putVis = copy.deepcopy(config.cam_euler_right)
                            # clamp_T = np.array([314.6360173, 4.62224229, 319.45580293])  # 夹取点偏移
                            #gui6.2
                            # clamp_T = np.array([270.82039642, 4.62224229, 324.26128874])  # 夹取点偏移
                            clamp_T = np.array([314.29237485 ,   0, 301.24587833]) 
                            clamp_point = GetThePinchPoint(pos_mren[sdgs], euler_putVis, clamp_T)
                            clamp_point[2] = config.pallet_recog_cam_height
                            # input(333333333)
                        else:
                            euler_putVis = copy.deepcopy(config.cam_euler_right)
                            euler_putVis['w'] = euler_putVis['w'] - 90
                            # clamp_T = np.array([314.6360173, 4.62224229, 319.45580293])  # 夹取点偏移
                            #gui6.2
                            # clamp_T = np.array([270.82039642, 4.62224229, 324.26128874])  # 夹取点偏移
                            clamp_T = np.array([314.29237485 ,   0, 301.24587833]) 
                            clamp_point = GetThePinchPoint(pos_mren[sdgs], euler_putVis, clamp_T)
                            clamp_point[2] = config.pallet_recog_cam_height
                            # input(444444444)                

                    

                    poss = []
                    #800
                    poss.append({'x':int(vector16[0]*1000),'y':int(vector16[1]*1000),'z':int(vector4[2]*1000),'u':int(euler10['u']*1000),'v':int(euler10['v']*1000),'w':int(euler10['w']*1000)})
                    #806
                    poss.append({'x':int(vector16[0]*1000),'y':int(vector16[1]*1000),'z':int(vector16[2]*1000),'u':int(euler10['u']*1000),'v':int(euler10['v']*1000),'w':int(euler10['w']*1000)})
                   
                    # hight = 1170 - (2-carton_height)*Hight
                    hight = 1200 - (2-carton_height)*Hight
                    config.log.logger.info(f"过渡点hight={hight}")
                    startPos = {'x':vector16[0],'y':vector16[1],'z': hight,'u':euler10['u'],'v':euler10['v'],'w':euler10['w']}
                    EndPos = {'x':clamp_point[0],'y':clamp_point[1],'z': hight,'u':euler_putVis['u'],'v':euler_putVis['v'],'w':euler_putVis['w']}               
                    # trans,poss_arm = route_planning3(startPos,EndPos,hight)
                    # trans,poss_arm = route_planning4(startPos,EndPos,hight)
                    # EndPos = {'x':clamp_point[0],'y':clamp_point[1],'z': hight,'u':euler_putVis['u'],'v':euler_putVis['v'],'w':euler_putVis['w']}
                    # 根据托盘位置选择旋转方向：左侧顺时针(CW)，右侧逆时针(CCW)
                    # if config.putPos_index < putPos_count:
                    #     trans,poss_arm = route_planning3_cw(startPos,EndPos,hight)
                    # else:
                    #     trans,poss_arm = route_planning3_ccw(startPos,EndPos,hight)

                    if project['act_parameter']['endAddress'][0]['location'] == "R13":
                        # trans,poss_arm = route_planning3_ccw(startPos,EndPos,hight)
                        trans,poss_arm = route_planning3_auto(startPos,EndPos,hight,preferred='ccw')
                        config.log.logger.info("放置到R13")
                    elif project['act_parameter']['endAddress'][0]['location'] == "R07" or project['act_parameter']['endAddress'][0]['location'] == "R7":
                        # trans,poss_arm = route_planning3_cw(startPos,EndPos,hight)
                        trans,poss_arm = route_planning3_auto(startPos,EndPos,hight,preferred='cw')
                        config.log.logger.info("放置到R7")
                    else:
                        trans,poss_arm = route_planning3_auto(startPos,EndPos,hight,preferred='cw')
                        config.log.logger.info("放置到其他")
                    if trans == False:
                        config.action = 1001
                        continue
                    count = len(poss_arm)
                    for i in poss_arm:
                        poss.append(i) 

                    #842
                    poss.append({'x':int(clamp_point[0]*1000),'y':int(clamp_point[1]*1000),'z':int(clamp_point[2]*1000),'u':int(euler_putVis['u']*1000),'v':int(euler_putVis['v']*1000),'w':int(euler_putVis['w']*1000)})
                    
                    EndPos = {'x':clamp_point[0],'y':clamp_point[1],'z':clamp_point[2],'u':euler_putVis['u'],'v':euler_putVis['v'],'w':euler_putVis['w']}  
                    lastPos = copy.deepcopy(EndPos)
                    limit_ok = True

                    for p in poss:
                        if not CheckLimit(p, "links_action13"):
                            config.action = 1001
                            limit_ok = False
                            break
                    if not limit_ok:
                        continue

                    # input(111112)
                    # 记录抓取状态：一键恢复(HFGN)时若仍处于抓取中，需先原路返回放下
                    config.holding = 'spindle'
                    # 原路放回的目标点：poss[1] 是纱锭实际抓取点(vector16)
                    config.holding_start = {'x': poss[1]['x']/1000, 'y': poss[1]['y']/1000, 'z': poss[1]['z']/1000,
                                            'u': poss[1]['u']/1000, 'v': poss[1]['v']/1000, 'w': poss[1]['w']/1000}
                    config.log.logger.info(f"纱锭抓取路径点个数: {len(poss)}, poss: {poss}")
                    config.setLinks.links_action13(poss)
                    
                    # vector74 = np.array([pos_mren[sdgs][0],pos_mren[sdgs][1],600])
                    vector74 = np.array([100,1100,600]) #
                    #UPFSdata = {
                    #    "progress": str(sdgs2+1)+"/"+str(sdgs1),
                    #    "describe":"A",
                    #    "palletInformation":project['task']['palletInformation']
                    #    }
                    #config.rcs.reportProgress("reportProgress",project['number'],UPFSdata) 
                    config.putPos_index += 1
                    sdgs += 1
                    sdgs2 += 1
                    zxgs += 1
                    print(8888888888888888888888888888888888888888888888888)
                    print(stateList3)
                    print(stateList4)
                    rcs2.progress = str(sdgs2) + "/" + str(sdgs1)
                    rcs2.act_status = 2
                    rcs2.arm_status = 1
                    rcs.progress = str(sdgs2) + "/" + str(sdgs1)
                    rcs.act_status = 2
                    rcs.arm_status = 1
                    rcs2.stateList1 = rcs.stateList1
                    rcs2.stateList2 = rcs.stateList2
                    stateList3,stateList4 = RCS(stateList3,stateList4,rcs,rcs2,A)
                    config.action = 18
                else: 
                    config.action = 18
         #pos_mren.remove(pos_mren[0])

        # if config.action == 17:#识别放置点，若上方有东西改放置位置
        #     if getStep() == False: 
        #         if config.hight > 1500:
        #            sdgs+=6
        #            config.action = 16
                   
     
        if config.action == 195:#移动到纸箱中心点进行高度识别
            if getStep() == False:
                center = copy.deepcopy(0.5*starVector+0.5*endVector)
                vector_box_center = GetTwiceIdentPoint(center, vector1, euler1, 800)
                
                config.vector_box_center = vector_box_center
                config.euler_box_center = euler1
                
                poss = []
                if carton_height == 2:
                    poss.append({'x':int(-0.038*1000),'y':int(18.407*1000),'z':int(-41.890*1000),'u':int(-0.098*1000),'v':int(23.482*1000),'w':int(0.087*1000)})
                else:
                    poss.append({'x':int(0*1000),'y':int(-1.408*1000),'z':int(-41.890*1000),'u':int(-0.082*1000),'v':int(55.569*1000),'w':int(0.046*1000)})
                poss.append({'x':int(vector_box_center[0]*1000),'y':int(vector_box_center[1]*1000),'z':int(vector_box_center[2]*1000),'u':int(euler1['u']*1000),'v':int(euler1['v']*1000),'w':int(euler1['w']*1000)})
                config.log.logger.info(f"poss={poss}")
                
                poss_box_center = np.array([vector_box_center[0], vector_box_center[1], vector_box_center[2]])
                poss_box_euler = euler1
                config.log.logger.info(f"poss_box_center={poss_box_center}")
                config.log.logger.info(f"poss_box_euler={poss_box_euler}")

                links = IdentificationAction3(poss_box_center, poss_box_euler, hight) 
                config.links = links
                # config.setLinks.links_action195(poss)
                config.action = 196
        
        if config.action == 196:#纸箱中心高度识别
            if getStep() == False:
                config.areaLength = int(Lenth * 2)
                config.areaWidth = int(Width * 2)
                config.links.append({'State':True, 'typeID': 14})
                config.log.logger.info(f"纸箱中心高度识别: areaLength={Lenth*2}, areaWidth={Width*2}")
                
                if config.manageConn.putVis():
                    check_height = config.hight
                    config.log.logger.info(f"纸箱中心高度: {check_height}mm")
                    if check_height < 950:
                        config.log.logger.warning(f"纸箱中心高度过低({check_height}mm < 950mm)，判断有纱锭，进入翻页识别流程")
                        config.from_height_check = True
                        config.action = 14
                    else:
                        config.log.logger.info(f"纸箱中心高度正常({check_height}mm >= 950mm)，开始搬运")
                        config.from_height_check = False

                        euler83 = { 'u':0, 'v':90, 'w':0+derW }
                        twice_ident_point = GetTwiceIdentPoint(vector80,vector1,euler83,500)
                        vector82 = copy.deepcopy(twice_ident_point)
                        links = IdentificationAction1(vector82,euler83, hight) 
                        # config.links = IdentificationCmd3(links,17,Lenth*2,Width*2,carton_dir)
                        config.links = IdentificationCmd3(links,17,Lenth*2,Width*2,1)
                        config.action = 20
                else:
                    config.log.logger.warning("纸箱中心高度识别失败，重试")
                    config.action = 196
        
        # if config.action == 20:#抓箱子放0置动作
        #     if getStep() == False:
        #         if carton_dir == 0:
        #            euler71 = { 'u':0, 'v':90, 'w':derW-45 }
        #            euler70 = { 'u':0, 'v':90, 'w':derW }
        #            vector71 = np.array([140,-3.68,308.059])
        #            #vector71 = np.array([110,6.5,320])
                   

        #         if carton_dir == 1:
        #             euler70 = { 'u':0, 'v':90, 'w':derW }
        #             euler71 = { 'u':0, 'v':90, 'w':derW -45}
        #             vector71 = np.array([140,-3.68,308.059])
        #         # if carton0 == 0:
        #         #     carton0 = 3
        #         zxgs = 0   
        #         config.boxfull = True
        #         vector85 = np.array([config.grab['x'],config.grab['y'],config.grab['z']])  
        #         vector85_2 = revolve({ 'u':0, 'v':0, 'w':derW }, config.vectorA@vector85)
        #         vector86 = np.array([-94.182,29,440.5])
        #         # vector1 = np.array([-132.465,  37.636,  463.242])#相机偏移
        #         real_point = GetRealPoint(vector82,vector85,euler70,vector86)
        #         clamp_point = GetThePinchPoint(real_point,euler71,vector71) #抓取点
        #         vector72 = copy.deepcopy(clamp_point)


        #         #vector86_2 = revolve(euler83, vector86)
        #         #vector87 = vector82+vector86_2+vector85_2-revolve(euler70, vector71)                    
        #         #vector72 = vector80-revolve(euler70, vector71)
        #         # vector73 = np.array([-980,867,316]) #推挤放置位置
        #         # #vector75 = np.array([-1438,867,316])
        #         vector74 = np.array([100,1100,600])
        #         # vector75 = np.array([-1460,867,316])#直接放置位置
        #         # vector76 = np.array([-1300,867,316])
        #         #之间间距550 原来480
        #         vector73 = np.array([-980,867,316]) #推挤放置位置
        #         #vector75 = np.array([-1438,867,316])
        #         # vector74 = np.array([100,1100,600])
        #         vector75 = np.array([-1480,867,316])#直接放置位置
        #         vector76 = np.array([-1300,867,316])
        #         #vector72 = vector87

        #         carton = []               
        #         carton.append(np.array([0,0,0]))
        #         carton.append(np.array([0,0,320]))
        #         carton.append(np.array([0,0,640]))

        #         vector75 = vector75+carton[carton0%3]

        #         vector81 = np.array([-1300,1200,316]) #右侧
        #         vector83 = np.array([-1300,1000,316]) #左侧

                
        #         # layer_x_offset = carton_height * (-10)
        #         # vector73 = vector73 + np.array([layer_x_offset, 0, 0])
        #         # vector75 = vector75 + np.array([layer_x_offset, 0, 0])
        #         # vector76 = vector76 + np.array([layer_x_offset, 0, 0])
        #         poss = []
        #         # if carton_height ==0:
        #         #     # poss.append({'x':int(35.002*1000),'y':int(-2.235*1000),'z':int(-53.306*1000),'u':int(40.270*1000),'v':int(62.361*1000),'w':int(-21.455*1000)})
        #         #     poss.append({'x':int(vector79[0]*1000),'y':int(vector79[1]*1000),'z':int((vector79[2])*1000),'u':int((-90)*1000),'v':int(90000),'w':int(0)})
        #         # elif carton_height ==1:
        #         #     poss.append({'x':int(vector79[0]*1000),'y':int(vector79[1]*1000),'z':int((vector79[2])*1000),'u':int((-90)*1000),'v':int(90000),'w':int(0)})
        #         # elif carton_height ==2 :
        #         #     poss.append({'x':int(vector79[0]*1000),'y':int(vector79[1]*1000),'z':int((vector79[2])*1000),'u':int((-90)*1000),'v':int(90000),'w':int(0)})
        #         if carton0 <= 2 :
        #             poss.append({'x':int(vector75[0]*1000),'y':int(vector75[1]*1000),'z':int((vector75[2])*1000),'u':int(0),'v':int(90000),'w':int(90000)})
        #             print("抓箱子直接动作")
        #             config.log.logger.info("抓箱子直接动作")
        #         else:
        #             vector79 = vector75+np.array([200,0,0])
        #             # aa = True
        #             poss.append({'x':int(vector79[0]*1000),'y':int(vector79[1]*1000),'z':int((vector79[2])*1000),'u':int(0),'v':int(90000),'w':int(90000)})
        #             print("抓箱子推动动作")
        #             config.log.logger.info("抓箱子推动动作")  
                
        #         # poss.append({'x':int(vector72[0]*1000),'y':int((vector72[1]-3)*1000),'z':int((vector72[2]+200)*1000),'u':int(euler70['u']*1000),'v':int(euler70['v']*1000),'w':int(euler70['w']*1000)})
        #         # poss.append({'x':int(vector72[0]*1000),'y':int((vector72[1]-3)*1000),'z':int((vector72[2]+100)*1000),'u':int(euler70['u']*1000),'v':int(euler70['v']*1000),'w':int(euler70['w']*1000)})
        #         poss.append({'x':int(vector72[0]*1000),'y':int((vector72[1]-3)*1000),'z':int((vector82[2])*1000),'u':int(euler71['u']*1000),'v':int(euler71['v']*1000),'w':int(euler71['w']*1000)})
        #         poss.append({'x':int(vector72[0]*1000),'y':int((vector72[1]-3)*1000),'z':int((vector72[2]+100)*1000),'u':int(euler71['u']*1000),'v':int(euler71['v']*1000),'w':int(euler71['w']*1000)})                                              
                
                
        #         # if carton0%2 == 1 or carton0 == 0:
        #         #     poss.append({'x':int(vector75[0]*1000),'y':int(vector75[1]*1000),'z':int((800)*1000),'u':int((-90)*1000),'v':int(90000),'w':int(0)})
        #         #     poss.append({'x':int(vector74[0]*1000),'y':int(vector74[1]*1000),'z':int((700)*1000),'u':int(-90000),'v':int(90000),'w':int(0)})
        #         #     poss.append({'x':int(vector75[0]*1000),'y':int(vector75[1]*1000),'z':int((vector75[2])*1000),'u':int((-90)*1000),'v':int(90000),'w':int(0)})
        #         #     poss.append({'x':int(vector75[0]*1000),'y':int(vector75[1]*1000),'z':int((vector75[2])*1000),'u':int((-90)*1000),'v':int(90000),'w':int(0)})
        #         #     print("抓箱子直接动作")
        #         #     config.log.logger.info("抓箱子直接动作")
        #         # else:
        #         #     poss.append({'x':int(vector73[0]*1000),'y':int(vector73[1]*1000),'z':int((800)*1000),'u':int((-90)*1000),'v':int(90000),'w':int(0)})
        #         #     poss.append({'x':int(vector74[0]*1000),'y':int(vector74[1]*1000),'z':int((700)*1000),'u':int(-90000),'v':int(90000),'w':int(0)})
        #         #     poss.append({'x':int(vector73[0]*1000),'y':int(vector73[1]*1000),'z':int((vector73[2])*1000),'u':int((-90)*1000),'v':int(90000),'w':int(0)})
        #         #     poss.append({'x':int(vector75[0]*1000),'y':int(vector75[1]*1000),'z':int((vector75[2])*1000),'u':int((-90)*1000),'v':int(90000),'w':int(0)})
        #         #     print("抓箱子推动动作")
        #         #     config.log.logger.info("抓箱子推动动作")
        #         if carton0 <= 2 or carton0 >= 4:
        #             poss.append({'x':int(vector76[0]*1000),'y':int(vector76[1]*1000),'z':int((1150)*1000),'u':int(0),'v':int(90000),'w':int(90000)})
        #             poss.append({'x':int(vector74[0]*1000),'y':int(vector74[1]*1000),'z':int((700)*1000),'u':int(0),'v':int(90000),'w':int(90000)})
        #             poss.append({'x':int(vector75[0]*1000),'y':int(vector75[1]*1000),'z':int((vector75[2])*1000),'u':int(0),'v':int(90000),'w':int(90000)})
        #             if carton0 >= 4:
        #                 poss.append({'x':int(vector79[0]*1000),'y':int(vector79[1]*1000),'z':int((vector79[2])*1000),'u':int(0),'v':int(90000),'w':int(90000)})
        #             else:
        #                 poss.append({'x':int(vector75[0]*1000),'y':int(vector75[1]*1000),'z':int((vector75[2])*1000),'u':int(0),'v':int(90000),'w':int(90000)})
        #             print("抓箱子直接动作")
        #             hight = 1150
        #             config.log.logger.info("抓箱子直接动作")
        #         else:
        #             poss.append({'x':int(vector73[0]*1000),'y':int(vector73[1]*1000),'z':int((800)*1000),'u':int(0),'v':int(90000),'w':int(90000)})
        #             poss.append({'x':int(vector74[0]*1000),'y':int(vector74[1]*1000),'z':int((700)*1000),'u':int(0),'v':int(90000),'w':int(90000)})
        #             poss.append({'x':int(vector73[0]*1000),'y':int(vector73[1]*1000),'z':int((vector73[2])*1000),'u':int(0),'v':int(90000),'w':int(90000)})
        #             poss.append({'x':int(vector75[0]*1000),'y':int(vector75[1]*1000),'z':int((vector75[2])*1000),'u':int(0),'v':int(90000),'w':int(90000)})
        #             print("抓箱子推动动作")
        #             hight = 800
        #             config.log.logger.info("抓箱子推动动作")                    
        #         config.log.logger.info(f"carton0={carton0}")
        #         # else:
        #         #     push_offset = np.array([-100,0,0])
        #         #     push_vector = vector73 + push_offset if (carton0//3)%2 == 0 else vector75 + push_offset
        #         #     poss.append({'x':int(push_vector[0]*1000),'y':int(push_vector[1]*1000),'z':int((900)*1000),'u':int((-90)*1000),'v':int(90000),'w':int(0)})
        #         #     poss.append({'x':int(vector74[0]*1000),'y':int(vector74[1]*1000),'z':int((700)*1000),'u':int(-90000),'v':int(90000),'w':int(0)})
        #         #     poss.append({'x':int(push_vector[0]*1000),'y':int(push_vector[1]*1000),'z':int((push_vector[2])*1000),'u':int((-90)*1000),'v':int(90000),'w':int(0)})
        #         #     poss.append({'x':int(push_vector[0]*1000),'y':int(push_vector[1]*1000),'z':int((push_vector[2])*1000),'u':int((-90)*1000),'v':int(90000),'w':int(0)})

                
        #         startPos = {'x':vector72[0],'y':vector72[1],'z': hight,'u':0,'v':90,'w':-45}
        #         EndPos = {'x':vector73[0],'y':vector73[1],'z': hight,'u':0,'v':90,'w':90}               
        #         trans,poss_arm = route_planning(startPos,EndPos,hight)
        #         if trans == False:
        #             config.action = 1001
        #             continue
        #         #poss = copy.deepcopy(poss_arm)
        #         count = len(poss_arm)
        #         config.log.logger.info(f"count={count},poss_arm={poss_arm}")
        #         for i in poss_arm:
        #             poss.append(i) 
        #         for i in range(0,7-count):
        #             poss.append(poss_arm[count-1]) 

        #         limit_ok = True
        #         for p in poss:
        #             if not CheckLimit(p, "links_action14"):
        #                 config.action = 1001
        #                 limit_ok = False
        #                 break
        #         if not limit_ok:
        #             continue
        #         config.log.logger.info(f"箱子poss={poss}")
        #         config.setLinks.links_action14(poss)

        #         carton0 +=1
        #         if carton0 == 6:
        #             carton0 = 0
        #             # config.action = 102
                
        #         config.action = 21
        
        if config.action == 20:#抓箱子放置动作
            # 非"回收托盘已满等待"状态下收到 HSBYWC: 按"要求重置回收托盘放置计数"处理(任意时刻都可清零)
            if rcs.hsbywc_received and not getattr(config, 'wait_hsbywc', False):
                rcs.hsbywc_received = False
                carton0 = 0
                config.log.logger.info("收到回收托盘搬运完成信号 HSBYWC(当前非满托盘等待状态)，carton0清零")
            # 回收托盘已满时，等待回收托盘搬运完成信号(HSBYWC)后才能继续放置
            if getattr(config, 'wait_hsbywc', False):
                if rcs.hsbywc_received:
                    config.wait_hsbywc = False
                    rcs.hsbywc_received = False
                    carton0 = 0  # 回收托盘已搬运完成(换新托盘), 纸箱放置计数清零
                    _clear_alarm("1008")
                    config.log.logger.info("收到回收托盘搬运完成信号 HSBYWC，清除1008报警，carton0清零，继续抓箱放置")
                else:
                    time.sleep(0.5)
                    continue
            if getStep() == False:
                if carton_dir == 0:
                   anglew = config.grab['w']
                   euler71 = { 'u':0, 'v':90, 'w':derW -45 - anglew }
                   angle = config.grab['w']
                   euler70 = { 'u':0, 'v':90, 'w':derW }
                #    vector71 = np.array([140,-3.68,308.059])
                #    vector71 =  np.array([140 ,-3.68,312.26128874   ]) 
                #    vector71 =  np.array([120  ,-3.68,312.26128874   ]) 
                #    vector71 =  np.array([105  ,-3.68,312.26128874   ]) 
                #    vector71 =  np.array([105  ,7,312.26128874   ])
                   vector71 =  np.array([170 ,   8, 304.247])
                   #vector71 = np.array([110,6.5,320])
                   

                if carton_dir == 1:
                    anglew = config.grab['w']
                    euler70 = { 'u':0, 'v':90, 'w':derW }
                    euler71 = { 'u':0, 'v':90, 'w':derW -45 - anglew }
                    # vector71 = np.array([140,-3.68,308.059])
                    # vector71 = np.array([140 ,-3.68,312.26128874   ]) 
                    # vector71 = np.array([105 ,-3.68,312.26128874   ]) 
                    vector71 =  np.array([170 ,   8, 304.247])
                # if carton0 == 0:
                #     carton0 = 3
                zxgs = 0   
                config.boxfull = True
                vector85 = np.array([config.grab['x'],config.grab['y'],config.grab['z']])  
                vector85_2 = revolve({ 'u':0, 'v':0, 'w':derW }, config.vectorA@vector85)
                # vector86 = np.array([-94.182,29,440.5])
                vector86 = np.array([-79.663,  30.927,  456.728])#相机偏移 2026-09-27重新标定#相机偏移
                # vector1 = np.array([-132.465,  37.636,  463.242])#相机偏移
                real_point = GetRealPoint(vector82,vector85,euler70,vector86)
                clamp_point = GetThePinchPoint(real_point,euler71,vector71) #抓取点
                vector72 = copy.deepcopy(clamp_point)


                #vector86_2 = revolve(euler83, vector86)
                #vector87 = vector82+vector86_2+vector85_2-revolve(euler70, vector71)                    
                #vector72 = vector80-revolve(euler70, vector71)
                # vector73 = np.array([-980,867,316]) #推挤放置位置
                # #vector75 = np.array([-1438,867,316])
                vector74 = np.array([100,1100,600])
                # vector75 = np.array([-1460,867,316])#直接放置位置
                # vector76 = np.array([-1300,867,316])
                #之间间距550 原来480
                vector73 = np.array([-980,867,310]) #推挤放置位置
                #vector75 = np.array([-1438,867,316])
                # vector74 = np.array([100,1100,600])
                vector75 = np.array([-1480,867,310])#直接放置位置
                # vector76 = np.array([-1300,867,310])
                vector76 =np.array([-1300,1000,310]) #左侧
                #vector72 = vector87

                carton = []               
                carton.append(np.array([0,0,0]))
                carton.append(np.array([0,0,300]))
                carton.append(np.array([0,0,600]))

                #vector75 = vector75+carton[carton0//2]
                # vector75 = vector75+carton[carton0%2]
                
                if carton0 <= 1:#carton_dir == 0:
                    vector81 = np.array([-1301,1264,280]) #右侧
                    hight = 950
                else:
                    vector81 = np.array([-1301,1050,280]) #左侧
                    hight = 1200
                vector81 = vector81+carton[carton0%2]

                poss = []
                if carton0 <= 1:
                    # vector81 = vector81+np.array([0,30,0])
                    # vector81 = vector81+np.array([0,10,0])
                    poss.append({'x':int(vector81[0]*1000),'y':int(vector81[1]*1000),'z':int((vector81[2]+20)*1000),'u':int(0),'v':int(90000),'w':int(135000)})
                    poss.append({'x':int(vector72[0]*1000),'y':int((vector72[1]-3)*1000),'z':int((vector82[2])*1000),'u':int(euler71['u']*1000),'v':int(euler71['v']*1000),'w':int(euler71['w']*1000)})
                    poss.append({'x':int(vector72[0]*1000),'y':int((vector72[1]-3)*1000),'z':int((vector72[2]+70)*1000),'u':int(euler71['u']*1000),'v':int(euler71['v']*1000),'w':int(euler71['w']*1000)})     
                    poss.append({'x':int(vector76[0]*1000),'y':int(vector76[1]*1000),'z':int((1100)*1000),'u':int(0),'v':int(90000),'w':int(135000)})
                    poss.append({'x':int(vector81[0]*1000),'y':int(vector81[1]*1000),'z':int((vector81[2])*1000),'u':int(0),'v':int(90000),'w':int(135000)})
                    poss.append({'x':int(vector81[0]*1000),'y':int(vector81[1]*1000),'z':int((vector81[2])*1000),'u':int(0),'v':int(90000),'w':int(135000)})
                    poss.append({'x':int(vector81[0]*1000),'y':int(vector81[1]*1000),'z':int((vector81[2])*1000),'u':int(0),'v':int(90000),'w':int(135000)})
                    print("抓箱子直接动作")
                    hight = 1100
                    config.log.logger.info("抓箱子直接动作")
                elif carton0 == 2:
                    # vector76 = np.array([-1308,690,310])
                    vector76 = np.array([-955,595,310])
                    poss.append({'x':int(vector81[0]*1000),'y':int(vector81[1]*1000),'z':int((vector81[2]+70)*1000),'u':int(0),'v':int(90000),'w':int(135000)})
                    poss.append({'x':int(vector72[0]*1000),'y':int((vector72[1]-3)*1000),'z':int((vector82[2])*1000),'u':int(euler71['u']*1000),'v':int(euler71['v']*1000),'w':int(euler71['w']*1000)})
                    poss.append({'x':int(vector72[0]*1000),'y':int((vector72[1]-3)*1000),'z':int((vector72[2]+70)*1000),'u':int(euler71['u']*1000),'v':int(euler71['v']*1000),'w':int(euler71['w']*1000)})   
                    print("抓箱子推动动作")
                    config.log.logger.info("抓箱子推动动作")
                    poss.append({'x':int(vector76[0]*1000),'y':int(vector76[1]*1000),'z':int((1100)*1000),'u':int(0),'v':int(90000),'w':int(135000)})
                    poss.append({'x':int(vector76[0]*1000),'y':int(vector76[1]*1000),'z':int((420)*1000),'u':int(0),'v':int(90000),'w':int(135000)})
                    poss.append({'x':int(vector81[0]*1000),'y':int(vector81[1]*1000),'z':int((420)*1000),'u':int(0),'v':int(90000),'w':int(135000)})
                    poss.append({'x':int(vector81[0]*1000),'y':int(vector81[1]*1000),'z':int((vector81[2]+70)*1000),'u':int(0),'v':int(90000),'w':int(135000)})
                    vector81 = np.array([-1308,720,310])
                    hight = 1200
                elif carton0 == 3:
                    # vector76 = np.array([-1308,690,310])
                    vector76 = np.array([-955,595,310])
                    poss.append({'x':int(vector81[0]*1000),'y':int(vector81[1]*1000),'z':int((vector81[2]+70)*1000),'u':int(0),'v':int(90000),'w':int(135000)})
                    poss.append({'x':int(vector72[0]*1000),'y':int((vector72[1]-3)*1000),'z':int((vector82[2])*1000),'u':int(euler71['u']*1000),'v':int(euler71['v']*1000),'w':int(euler71['w']*1000)})
                    poss.append({'x':int(vector72[0]*1000),'y':int((vector72[1]-3)*1000),'z':int((vector72[2]+70)*1000),'u':int(euler71['u']*1000),'v':int(euler71['v']*1000),'w':int(euler71['w']*1000)})   
                    print("抓箱子推动动作")
                    config.log.logger.info("抓箱子推动动作")
                    poss.append({'x':int(vector76[0]*1000),'y':int(vector76[1]*1000),'z':int((1100)*1000),'u':int(0),'v':int(90000),'w':int(135000)})
                    poss.append({'x':int(vector76[0]*1000),'y':int(vector76[1]*1000),'z':int((720)*1000),'u':int(0),'v':int(90000),'w':int(135000)})
                    poss.append({'x':int(vector81[0]*1000),'y':int(vector81[1]*1000),'z':int((720)*1000),'u':int(0),'v':int(90000),'w':int(135000)})
                    poss.append({'x':int(vector81[0]*1000),'y':int(vector81[1]*1000),'z':int((vector81[2]+70)*1000),'u':int(0),'v':int(90000),'w':int(135000)})
                    vector81 = np.array([-1308,720,310])
                    hight = 1200
                
                config.log.logger.info("抓箱子推动动作 ")                    
                config.log.logger.info(f"carton0={carton0}")
                # else:
                #     push_offset = np.array([-100,0,0])
                #     push_vector = vector73 + push_offset if (carton0//3)%2 == 0 else vector75 + push_offset
                #     poss.append({'x':int(push_vector[0]*1000),'y':int(push_vector[1]*1000),'z':int((900)*1000),'u':int((-90)*1000),'v':int(90000),'w':int(0)})
                #     poss.append({'x':int(vector74[0]*1000),'y':int(vector74[1]*1000),'z':int((700)*1000),'u':int(-90000),'v':int(90000),'w':int(0)})
                #     poss.append({'x':int(push_vector[0]*1000),'y':int(push_vector[1]*1000),'z':int((push_vector[2])*1000),'u':int((-90)*1000),'v':int(90000),'w':int(0)})
                #     poss.append({'x':int(push_vector[0]*1000),'y':int(push_vector[1]*1000),'z':int((push_vector[2])*1000),'u':int((-90)*1000),'v':int(90000),'w':int(0)})

                
                startPos = {'x':vector72[0],'y':vector72[1],'z': hight,'u':0,'v':90,'w':-45}
                # if carton0 >= 4:
                #     EndPos = {'x':vector81[0],'y':vector81[1],'z': hight,'u':0,'v':90,'w':135} 
                # else:
                #     EndPos = {'x':vector81[0],'y':vector81[1],'z': hight,'u':0,'v':90,'w':135}   
                if carton0 < 4:
                    EndPos = {'x':vector76[0],'y':vector76[1],'z': hight,'u':0,'v':90,'w':135} 
                else:
                    EndPos = {'x':vector76[0],'y':vector76[1],'z': hight,'u':0,'v':90,'w':135}  
                trans,poss_arm = route_planning(startPos,EndPos,hight)
                if trans == False:
                    config.action = 1001
                    continue
                #poss = copy.deepcopy(poss_arm)
                count = len(poss_arm)
                config.log.logger.info(f"count={count},poss_arm={poss_arm}")
                for i in poss_arm:
                    poss.append(i) 
                for i in range(0,7-count):
                    poss.append(poss_arm[count-1]) 

                limit_ok = True
                for p in poss:
                    if not CheckLimit(p, "links_action14"):
                        config.action = 1001
                        limit_ok = False
                        break
                if not limit_ok:
                    continue
                config.log.logger.info(f"箱子poss={poss}")
                # 记录抓取状态：一键恢复(HFGN)时若仍处于抓取中，需先原路返回放下
                config.holding = 'carton'
                # 原路放回的目标点：poss[2] 是纸箱抓取点正上方(vector72 z+70)
                config.holding_start = {'x': poss[2]['x']/1000, 'y': poss[2]['y']/1000, 'z': poss[2]['z']/1000,
                                        'u': poss[2]['u']/1000, 'v': poss[2]['v']/1000, 'w': poss[2]['w']/1000}
                config.setLinks.links_action14(poss)

                carton0 +=1
                if carton0 == 4:
                    carton0 = 0
                    time.sleep(20)
                    # config.action = 102
                    # 回收托盘已放满4个箱子，上报报警并等待回收托盘搬运完成信号(HSBYWC)
                    config.wait_hsbywc = True
                    rcs.hsbywc_received = False
                    _add_alarm("error", "1008", "回收托盘已满需更换",
                               describe="回收托盘已满，需要更换托盘",
                               method="更换新的回收托盘，清理已满的托盘",
                               reason="回收托盘已满、托盘容量达到上限")
                    config.log.logger.info("回收托盘已放满4个箱子，上报1008报警，等待 HSBYWC 信号")
                
                # 正常流程(当前位置物料已取完、纸箱已放到回收托盘): 明确标记为"有纸箱",
                # 不参与拆垛托盘(1004)的连续无箱判定, 只做正常的换位置
                no_carton_at_pos = False
                destack_no_carton_count = 0
                config.action = 21

        if config.action == 21:#循环
            if getStep() == False:
                # 纸箱抓放动作已完成，夹爪已放开，清除抓取状态
                config.holding = ''
                config.holding_start = None
                cartonCount += 1
                # 拆垛托盘在位判定: action2判定当前位置无纸箱时会置 no_carton_at_pos 并跳到本动作
                if no_carton_at_pos:
                    no_carton_at_pos = False
                    if _cs_test_active():
                        destack_no_carton_count = 0   # CS测试模式不做1004判定, 避免中断测试
                    else:
                        destack_no_carton_count += 1
                        config.log.logger.info(f"拆垛托盘检查: 当前位置无纸箱, 连续无箱={destack_no_carton_count}/6 "
                                               f"(carton_dir={carton_dir}, carton_height={carton_height})")
                        if destack_no_carton_count >= 6:
                            _add_alarm("error", "1004", "无可用拆垛托盘",
                                       describe="连续6个位置均未识别到纸箱，判定无可用拆垛托盘",
                                       method="检查拆垛托盘是否放置到位、是否在视觉视野内，补充拆垛托盘后重新下发任务",
                                       reason="看纸箱连续6个位置无纸箱")
                            _set_task_error(1004, "No destacking pallet")
                            destack_no_carton_count = 0
                            config.log.logger.error("连续6个位置均未识别到纸箱，判定无可用拆垛托盘，任务结束")
                            # 无可用拆垛托盘: 机械臂先回到初始点, 再进入 action 1001 结束任务
                            vectorStart = np.array([config.currentPos['x'],config.currentPos['y'],config.currentPos['z']])
                            eulerStart = { 'u':config.currentPos['u'], 'v':config.currentPos['v'], 'w':config.currentPos['w'] }
                            config.database.insert(str(current_time),0,vectorStart[0],vectorStart[1],vectorStart[2],eulerStart['u'],eulerStart['v'],eulerStart['w'])
                            hight = 1100
                            startPos = copy.deepcopy(config.currentPos)
                            EndPos = {'x':583,'y':1101,'z':hight,'u':0,'v':90,'w':0}
                            trans,poss_arm = route_planning(startPos,EndPos,hight)
                            if trans == False:
                                config.log.logger.error("无可用拆垛托盘回初始点路径规划失败，中止回位")
                                config.links = []
                            elif all(CheckLimit(p, "无拆垛托盘回初始点") for p in poss_arm):
                                poss = copy.deepcopy(poss_arm)
                                count = len(poss_arm)
                                for i in range(0,8-count):
                                    poss.append(poss_arm[len(poss_arm)-1])
                                config.links = config.setLinks.links_action22(poss)#回到初始点
                            else:
                                config.log.logger.error("无可用拆垛托盘回初始点路径超限，中止回位")
                                config.links = []
                            config.action = 1001
                            continue
                else:
                    destack_no_carton_count = 0   # 正常取到纸箱, 说明托盘在位, 清空无箱计数
                if carton_height >= 0 :
                    if carton_dir == 0 :
                        carton_dir = 1
                    else: 
                        carton_dir = 0
                        # if cartonCount % 3 == 0:
                        carton_height -= 1
                    after_place = True  # 放置纸箱后跳回action 1，过渡点用1150
                    config.action = 1
                if carton_height == -1:
                    config.action = 1000
                    rcs.act_status = 4
                    rcs2.act_status = 4
                    rcs.arm_status = 0
                    rcs2.arm_status = 0
                    #sdgs1
                if sdgs1 <= sdgs2 :
                    
                    print(f"sdgs = {sdgs1}")
                    print(f"sdgs2 = {sdgs2}")
                    # input(1)
                    config.action = 1000
                    rcs.act_status = 4
                    rcs2.act_status = 4
                    rcs.arm_status = 0
                    rcs2.arm_status = 0
                    rcs.CurrentStatus = "Idle"
                #gui
                # if sdgs2 >= 12:
                if sdgs2 >= config.fznumber:
                    print(f"sdgs2 = {sdgs2},real_spindle_count = {real_spindle_count}")
                    #input(2)
                    config.action = 1000
                    rcs.act_status = 4
                    rcs2.act_status = 4
                    rcs.arm_status = 0
                    rcs2.arm_status = 0
                    rcs.CurrentStatus = "Idle"
                #if cartonCount == 2:
                #    config.action = 99999999

        if config.action == 101:#纱锭托盘满
            if getStep() == False:
                sdgs = 0

        if config.action == 100: #结束回复
            if getStep() == False:
                flag_a = 0
                config.action = 133
                if carton_height == -1:
                    config.action = 99999999
                    break
        if config.action == 1000: #结束回复
            if getStep() == False:
                flag_a = 0
                config.log.logger.info("任务完成，等待新任务...")
                _set_task_success()
                
                if carton_height == -1:
                    carton_dir = 0
                    carton_height = 2
                    saved_ident_pose = [None, None]  # 清空二次识别缓存, 看纸箱定位重新学习
                count = 0
                # carton0 = 0
                sdgs = 0
                sdgs1 = 0
                sdgs2 = 0
                pallet_stack_checked = False  # 新任务重新做一次来源托盘物料校验
                destack_no_carton_count = 0   # 新任务重置拆垛托盘无箱计数
                no_carton_at_pos = False
                pallet_recog_fail_count = 0   # 新任务重置放置托盘识别失败计数
                pallet_recognized_task = False     # 新任务重新在动作开始时识别放置托盘
                pallet_cycle_from_action1 = False
                
                config.putPos_index = 0
                config.fznumber = 1
                frequency = 0
                cartonCount = 0
                putPos_count = 0
                config.circles_identify_count = 0  # 重置识别次数
                a = 0
                if config.boxfull:
                    #加入机械臂回到初始点的动作
                    vectorStart = np.array([config.currentPos['x'],config.currentPos['y'],config.currentPos['z']])
                    eulerStart = { 'u':config.currentPos['u'], 'v':config.currentPos['v'], 'w':config.currentPos['w'] }
                    config.database.insert(str(current_time),0,vectorStart[0],vectorStart[1],vectorStart[2],eulerStart['u'],eulerStart['v'],eulerStart['w'])
                    hight = 1100
                    startPos = copy.deepcopy(config.currentPos)
                    # EndPos = {'x':583,'y':1101,'z':hight,'u':0,'v':90,'w':0}    
                    EndPos = {'x':583,'y':1101,'z':hight,'u':0,'v':90,'w':0}             
                    trans,poss_arm = route_planning(startPos,EndPos,hight)
                    # 超限检测：任一路径点超限则中止回到初始点
                    if all(CheckLimit(p, "boxfull回初始点") for p in poss_arm):
                        poss = copy.deepcopy(poss_arm)
                        count = len(poss_arm)
                        for i in range(0,8-count):
                            poss.append(poss_arm[len(poss_arm)-1])
                        config.links = config.setLinks.links_action22(poss)#回到初始点 
                    else:
                        config.log.logger.error("boxfull 回初始点路径超限，中止回位")
                        config.links = [] 
                while a == 0:
                    project = rcs.business_queue.get()
                    # 任务前检查设备状态，掉线则拒绝任务并等待恢复
                    ok, err_code, err_msg = _check_devices_before_task()
                    if not ok:
                        _set_task_error(err_code, err_msg)
                        config.log.logger.warning(f"Device offline, task rejected: {err_msg}")
                        while True:
                            time.sleep(3)
                            ok2, _, _ = _check_devices_before_task()
                            if ok2:
                                _set_task_success()
                                config.log.logger.info("Device recovered, ready for new task")
                                break
                        continue
                    if project['act_name'] == 'HFGN':
                        run_hfgn(rcs, rcs2)
                        continue
                    if project['act_name'] in ('CS1', 'CS2', 'CS3', 'CS4', 'CS5', 'CS6'):
                        # 测试任务: 沿用当前 carton_dir/carton_height 与二次识别缓存, 直接进入动作链
                        _cs_task_begin(project, project['act_name'])
                        config.action = 133
                        break
                    rcs2.act_parameter = project['act_parameter']
                    print("新任务参数:", rcs2.act_parameter)
                    rcs2.act_id = rcs.act_id
                    rcs2.act_name = rcs.act_name
                    print("新任务:", project)
                    # time.sleep(1)
                    if project['act_name'] == 'CXQS':
                        rcs2.act_parameter = rcs.act_parameter
                        rcs2.act_id = rcs.act_id
                        rcs2.act_name = rcs.act_name
                        stateList3 = project['act_parameter']['startAddress'][0]['count']
                        stateList4 = project['act_parameter']['endAddress'][0]['count']
                        rcs2.act_parameter = rcs.act_parameter
                        rcs2.progress = str(0) + "/" + str(project['act_parameter']['count'])
                        rcs2.act_status = 2
                        rcs2.arm_status = 1
                        rcs.progress = str(0) + "/" + str(project['act_parameter']['count'])
                        rcs.act_status = 2
                        rcs.arm_status = 1
                        rcs.cc = 0
                        rcs2.cc = rcs.cc
                        rcs2.stateList1 = rcs.stateList1
                        rcs2.stateList2 = rcs.stateList2
                        materialID = project['act_parameter']['materialID']
                        config.carton_numder = MatchCartonByMaterial(materialID)
                        config.log.logger.info(f"新任务 - 物料ID: {materialID}, 匹配纸箱类型: {config.carton_numder}")
                        a = 1
                        sdgs1 = project['act_parameter']['count']
                        A = project['act_parameter']['count']
                        if config.boxfull:
                            zxgs = 0
                            config.action = 133
                        else:
                            
                            config.action = 160
        if config.action == 1001: #结束回复
            if getStep() == False:
                rcs.CurrentStatus = "Idle"
                rcs.act_status = 5
                rcs2.act_status = 5
                rcs.arm_status = 2
                rcs2.arm_status = 2
                flag_a = 0
                config.log.logger.info("Task failed, waiting for new task...")
                # 添加任务失败报警（若未由相机掉线等设备异常设置，则标记为任务异常）
                if rcs.ret_code == 0:
                    _add_alarm("error", "1030", "任务执行失败",
                               describe="任务执行过程中失败",
                               method="查看任务日志定位详细原因",
                               reason="任务执行异常")
                    _set_task_error(1030, "Task execution failed")
                
                # if carton_height == -1:
                #     carton_dir = 0
                #     carton_height = 2
                carton_dir = 0
                carton_height = 2
                count = 0
                carton0 = 0
                sdgs = 0
                sdgs1 = 0
                sdgs2 = 0
                pallet_stack_checked = False  # 新任务重新做一次来源托盘物料校验
                destack_no_carton_count = 0   # 新任务重置拆垛托盘无箱计数
                no_carton_at_pos = False
                pallet_recog_fail_count = 0   # 新任务重置放置托盘识别失败计数
                pallet_recognized_task = False     # 新任务重新在动作开始时识别放置托盘
                pallet_cycle_from_action1 = False
                saved_ident_pose = [None, None]  # 清空二次识别缓存, 看纸箱定位重新学习
                # zxgs = 0
                config.putPos_index = 0
                config.fznumber = 1
                putPos_count = 0
                frequency = 0
                cartonCount = 0
                config.circles_identify_count = 0  # 重置识别次数
                config.single_spindle_error = 0  # 重置单个纱锭识别异常码
                a = 0
                while a == 0:
                    project = rcs.business_queue.get()
                    # 任务前检查设备状态，掉线则拒绝任务并等待恢复
                    ok, err_code, err_msg = _check_devices_before_task()
                    if not ok:
                        _set_task_error(err_code, err_msg)
                        config.log.logger.warning(f"Device offline, task rejected: {err_msg}")
                        while True:
                            time.sleep(3)
                            ok2, _, _ = _check_devices_before_task()
                            if ok2:
                                _set_task_success()
                                config.log.logger.info("Device recovered, ready for new task")
                                break
                        continue
                    if project['act_name'] == 'HFGN':
                        run_hfgn(rcs, rcs2)
                        continue
                    if project['act_name'] in ('CS1', 'CS2', 'CS3', 'CS4', 'CS5', 'CS6'):
                        # 测试任务: 沿用当前 carton_dir/carton_height 与二次识别缓存, 直接进入动作链
                        _cs_task_begin(project, project['act_name'])
                        config.action = 133
                        break
                    rcs2.act_parameter = project['act_parameter']
                    print("新任务参数:", rcs2.act_parameter)
                    rcs2.act_id = rcs.act_id
                    rcs2.act_name = rcs.act_name
                    print("新任务:", project)
                    #time.sleep(1)
                    if project['act_name'] == 'CXQS':
                        rcs2.act_parameter = rcs.act_parameter
                        rcs2.act_id = rcs.act_id
                        rcs2.act_name = rcs.act_name
                        stateList3 = project['act_parameter']['startAddress'][0]['count']
                        stateList4 = project['act_parameter']['endAddress'][0]['count']
                        rcs2.act_parameter = rcs.act_parameter
                        rcs2.progress = str(0) + "/" + str(project['act_parameter']['count'])
                        rcs2.act_status = 2
                        rcs2.arm_status = 1
                        rcs.progress = str(0) + "/" + str(project['act_parameter']['count'])
                        rcs.act_status = 2
                        rcs.arm_status = 1
                        rcs.cc = 0
                        rcs2.cc = rcs.cc
                        rcs2.stateList1 = rcs.stateList1
                        rcs2.stateList2 = rcs.stateList2
                        materialID = project['act_parameter']['materialID']
                        config.carton_numder = MatchCartonByMaterial(materialID)
                        config.log.logger.info(f"新任务 - 物料ID: {materialID}, 匹配纸箱类型: {config.carton_numder}")
                        a = 1
                        sdgs1 = project['act_parameter']['count']
                        A = project['act_parameter']['count']
                        # config.action = 133
                        if config.boxfull:
                            zxgs = 0
                            config.action = 133
                        else:
                            
                            config.action = 160
        if config.action == 102:#纸箱托盘满
            if getStep() == False:
                carton0 = 0
                config.action = 300
        time.sleep(0.01)
        
     

def run_hfgn(rcs, rcs2):
    """一键恢复(HFGN)：机械臂门字移动回到初始点"""
    def _hfgn_alarm(level, code, desc, describe="", method="", reason=""):
        """本函数为模块级函数，取不到 SCARAMain 内的 _add_alarm，用传入的 rcs/rcs2 上报报警"""
        rcs.add_alarm(level, code, desc, describe, method, reason)
        rcs2.add_alarm(level, code, desc, describe, method, reason)
        config.log.logger.warning(f"[Alarm] [{level}] {code} - {desc}")

    config.log.logger.info("一键恢复 HFGN：机械臂门字移动回到初始点")
    rcs.act_name = 'HFGN'
    rcs.act_status = 2
    rcs.arm_status = 1
    rcs2.act_name = 'HFGN'
    rcs2.act_status = 2
    rcs2.arm_status = 1
    # 清空可能残留的运动动作
    config.links = []
    
    try:
        # 1. 机械臂初始化（同 StarStartUpPreparation linkstar：停止→清计数器→查位→设速→输出复位→启动）
        config.log.logger.info("HFGN 机械臂初始化 (linkstar)")
        config.setLinks.linkstar()
        init_timeout = time.time() + 30
        while getStep() is not False:
            time.sleep(0.1)
            if time.time() > init_timeout:
                config.log.logger.error("HFGN 机械臂初始化等待超时")
                break
        # 2. 机械臂回到初始点
        # config.setLinks.gripperControl(0)#KAI
        # time.sleep(0.5)
        # input("请确认机械臂已停止，然后按任意键继续...")
        # config.setLinks.gripperControl(1)
        # input("请确认机械臂已打开，然后按任意键继续...")
        # time.sleep(0.5)
        # 先查询控制器实时位姿，避免用启动初值(0,0)导致首点奇异、限位误报
        if config.scara.GetPostion():
            startPos = copy.deepcopy(config.currentPos)
            config.log.logger.info(f"HFGN 已刷新机械臂实时位姿: {startPos}")
        else:
            # 查询实时位姿失败(可能掉线/超时)：放弃一键恢复，避免用初值(0,0)规划出错误/危险轨迹
            config.log.logger.error("HFGN 获取机械臂实时位姿失败，取消一键恢复")
            _hfgn_alarm("error", "1030", "任务执行失败",
                       describe="一键恢复HFGN取消：获取机械臂实时位姿失败",
                       method="检查机械臂连接后重试",
                       reason="无法获取机械臂当前位姿")
            rcs.ret_code = 1030
            rcs.act_status = 5
            rcs.arm_status = 2
            rcs2.ret_code = 1030
            rcs2.act_status = 5
            rcs2.arm_status = 2
            rcs.CurrentStatus = "Idle"
            rcs2.CurrentStatus = "Idle"
            return
        hight = 1100
        # ==================== 情况1：正在抓取纱锭/纸箱 → 先返回起始点放下 ====================
        # links_action22 在运动结束时打开夹爪，物料就放回原抓取动作的起始点
        if getattr(config, 'holding', '') != '' and getattr(config, 'holding_start', None) is not None:
            kind = '纱锭' if config.holding == 'spindle' else '纸箱'
            back_end = copy.deepcopy(config.holding_start)
            config.log.logger.info(f"HFGN 检测到正在抓取{kind}，先返回起始点放下: {back_end}")
            trans, poss_back = route_planning(startPos, back_end, hight)
            # 超限检测：任一路径点超限即中止一键恢复，不继续执行
            for p in poss_back:
                if not CheckLimit(p, "HFGN回退放下"):
                    config.log.logger.error("HFGN 返回放下路径点超限，取消一键恢复")
                    _hfgn_alarm("error", "1030", "任务执行失败",
                               describe="一键恢复HFGN取消：返回放下路径点超出关节限位",
                               method="检查目标位置与机械臂状态",
                               reason="返回放下路径点超出软件限位")
                    rcs.ret_code = 1030
                    rcs.act_status = 5
                    rcs.arm_status = 2
                    rcs2.ret_code = 1030
                    rcs2.act_status = 5
                    rcs2.arm_status = 2
                    rcs.CurrentStatus = "Idle"
                    rcs2.CurrentStatus = "Idle"
                    return
            poss_back_8 = copy.deepcopy(poss_back)
            count_back = len(poss_back)
            for i in range(0, 8 - count_back):
                poss_back_8.append(poss_back[count_back - 1])
            config.links = config.setLinks.links_action22(poss_back_8)  # 运动结束时打开夹爪，放下物料
            back_timeout = time.time() + 60
            while getStep() is not False:
                time.sleep(0.1)
                if time.time() > back_timeout:
                    config.log.logger.error("HFGN 返回放下等待超时")
                    break
            # 纸箱：返回到位后再接通 Y022 释放纸箱（纱锭由程序22自动开夹爪，无需处理）
            if config.holding == 'carton':
                config.log.logger.info("HFGN 纸箱返回到位，接通夹爪(Y022)释放纸箱")
                config.setLinks.gripperControl(0)
                grip_timeout = time.time() + 30
                while getStep() is not False:
                    time.sleep(0.1)
                    if time.time() > grip_timeout:
                        config.log.logger.error("HFGN 纸箱夹爪(Y022)控制等待超时")
                        break
            config.holding = ''
            config.holding_start = None
            config.log.logger.info(f"✅ HFGN 已将{kind}返回放下，继续回初始点")
            # 返程放下后刷新实时位姿，作为回初始点的起点
            if config.scara.GetPostion():
                startPos = copy.deepcopy(config.currentPos)
            else:
                startPos = copy.deepcopy(back_end)
        # ==================== 情况2：未抓取物料 → 直接回初始点 ====================
        EndPos = {'x': 583, 'y': 1101, 'z': hight, 'u': 0, 'v': 90, 'w': 0}
        trans, poss_arm = route_planning(startPos, EndPos, hight)
        # 超限检测：任一路径点超限即中止一键恢复，不继续执行
        for p in poss_arm:
            if not CheckLimit(p, "HFGN"):
                config.log.logger.error("HFGN 路径点超限，取消一键恢复")
                _hfgn_alarm("error", "1030", "任务执行失败",
                           describe="一键恢复HFGN取消：路径点超出关节限位",
                           method="检查目标位置与机械臂状态",
                           reason="路径点超出软件限位")
                rcs.ret_code = 1030
                rcs.act_status = 5
                rcs.arm_status = 2
                rcs2.ret_code = 1030
                rcs2.act_status = 5
                rcs2.arm_status = 2
                rcs.CurrentStatus = "Idle"
                rcs2.CurrentStatus = "Idle"
                return
        poss = copy.deepcopy(poss_arm)
        count = len(poss_arm)
        for i in range(0, 8 - count):
            poss.append(poss_arm[len(poss_arm) - 1])
        config.links = config.setLinks.links_action22(poss)  # 回到初始点
        # 等待回初始点动作执行完成（带超时保护）
        timeout = time.time() + 60
        while getStep() is not False:
            time.sleep(0.1)
            if time.time() > timeout:
                config.log.logger.error("一键恢复 HFGN 等待机械臂到位超时")
                break
        config.log.logger.info("✅ 一键恢复 HFGN 完成，机械臂已回到初始点")
        rcs.ret_code = 0
        rcs.act_status = 4
        rcs.arm_status = 0
        rcs2.ret_code = 0
        rcs2.act_status = 4
        rcs2.arm_status = 0
    except Exception as e:
        config.log.logger.error(f"❌ 一键恢复 HFGN 异常: {e}")
        if rcs.ret_code == 0:
            _hfgn_alarm("error", "1030", "任务执行失败",
                       describe=f"一键恢复HFGN异常: {e}",
                       method="检查机械臂与PLC状态",
                       reason="HFGN执行过程中发生异常")
            rcs.ret_code = 1030
        rcs.act_status = 5
        rcs.arm_status = 2
        rcs2.act_status = 5
        rcs2.arm_status = 2
    rcs.CurrentStatus = "Idle"
    rcs2.CurrentStatus = "Idle"


def main():
    # 读取配置
    config.reparam()
    # 初始化状态机
    config.sys_state()
    # 初始化LOG
    config.loginit()
    # 初始化线程

    # 机械臂
    Thread(target=SCARAMain,daemon=True).start()
    # 视觉
   # Thread(target=RealsenseRun,daemon=True).start()
    # 发送接收处理
    Thread(target=MainRun,daemon=True).start()



    mainthread = Thread(target=RCSConn,daemon=True)
    mainthread.start()
    mainthread.join()
    


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        config.log.logger.info("Main Error:" + str(e.args))
